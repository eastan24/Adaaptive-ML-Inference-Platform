"""Inference HTTP API, with pluggable scheduling (FIFO, fixed or dynamic batching).

Run:
    AIP_SCHEDULER=dynamic uvicorn gateway.api:app --port 8000

Configuration (env vars, or create_app() arguments in tests):
    AIP_MODEL, AIP_MODEL_VERSION     which checkpoint to serve       (cnn, v1)
    AIP_DEVICE                       cpu | mps | cuda                 (cpu)
    AIP_CHECKPOINT_DIR               where checkpoints live           (checkpoints)
    AIP_SCHEDULER                    fifo | fixed | dynamic           (fifo)
    AIP_MAX_BATCH_SIZE, AIP_MAX_WAIT_MS   override the policy defaults
    AIP_QUEUE_CAPACITY               bounded queue size               (128)
    AIP_DEFAULT_DEADLINE_MS          deadline if the client sends none (100)

Endpoints:
    GET  /healthz   liveness:  the process is up
    GET  /readyz    readiness: model loaded, warmed up, scheduler running
    GET  /v1/models model info + scheduler settings and counters
    POST /v1/models/{name}/versions/{version}:predict
         body: {"image_b64": "<base64 PNG>", "deadline_ms": 50}   (deadline optional)

Status codes:
    200 prediction          400 bad image               404 unknown model/version
    429 queue full (backpressure, with Retry-After)     503 not ready / shutting down
    504 deadline passed before the request could run    500 execution failed

Request path:
    handler: validate -> preprocess -> InferenceRequest -> admission (bounded queue)
             -> await future                     (the event loop stays free meanwhile)
    scheduler (scheduler/dynamic_batcher.py): forms batches -> execution thread
             -> completes each future with that request's row of the output
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from gateway.admission_control import AdmissionController
from runtime.model_loader import LoadedModel, load_model
from runtime.preprocessing import ImagePreprocessor
from runtime.torch_engine import TorchEngine
from scheduler.deadline_manager import DeadlineManager
from scheduler.dynamic_batcher import build_scheduler
from scheduler.request import DeadlineExceeded, InferenceRequest, InferenceResult, SchedulerStopped


class PredictRequest(BaseModel):
    image_b64: str
    deadline_ms: float | None = Field(default=None, gt=0, description="latency budget for this request")


class Timing(BaseModel):
    queue_ms: float       # arrival -> its batch was dispatched (includes batch-formation wait)
    execution_ms: float   # forward pass of the batch it was part of
    total_ms: float       # server-side arrival -> response ready


class PredictResponse(BaseModel):
    model: str
    version: str
    label: int
    class_name: str
    probabilities: list[float]
    batch_size: int       # how many requests shared this forward pass
    scheduler: str
    timing: Timing


def _env_float(name: str) -> float | None:
    v = os.getenv(name)
    return float(v) if v not in (None, "") else None


def create_app(
    model_name: str | None = None,
    model_version: str | None = None,
    device: str | None = None,
    checkpoint_dir: str | None = None,
    loaded_model: LoadedModel | None = None,
    scheduler: str | None = None,
    max_batch_size: int | None = None,
    max_wait_ms: float | None = None,
    queue_capacity: int | None = None,
    default_deadline_ms: float | None = None,
) -> FastAPI:
    """Build the app. Tests pass `loaded_model` directly; production loads from disk."""
    model_name = model_name or os.getenv("AIP_MODEL", "cnn")
    model_version = model_version or os.getenv("AIP_MODEL_VERSION", "v1")
    device = device or os.getenv("AIP_DEVICE", "cpu")
    checkpoint_dir = checkpoint_dir or os.getenv("AIP_CHECKPOINT_DIR", "checkpoints")
    policy = scheduler or os.getenv("AIP_SCHEDULER", "fifo")
    if max_batch_size is None and _env_float("AIP_MAX_BATCH_SIZE") is not None:
        max_batch_size = int(_env_float("AIP_MAX_BATCH_SIZE"))
    if max_wait_ms is None:
        max_wait_ms = _env_float("AIP_MAX_WAIT_MS")
    queue_capacity = queue_capacity or int(_env_float("AIP_QUEUE_CAPACITY") or 128)
    deadlines = DeadlineManager(default_deadline_ms or _env_float("AIP_DEFAULT_DEADLINE_MS") or 100.0)

    state: dict = {"ready": False}

    def _load_and_warm() -> dict:
        lm = loaded_model or load_model(model_name, model_version, device, Path(checkpoint_dir))
        engine = TorchEngine(lm)
        engine.warmup()
        return {"model": lm, "engine": engine,
                "pre": ImagePreprocessor.from_metadata(lm.metadata),
                "classes": lm.metadata.get("classes", [])}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load + warm up off the event loop. If this raises, startup fails and
        # the server never reports ready (spec: "Model loading fails -> never
        # mark worker as ready").
        state.update(await asyncio.to_thread(_load_and_warm))
        sched = build_scheduler(policy, state["engine"], queue_capacity=queue_capacity,
                                max_batch_size=max_batch_size, max_wait_ms=max_wait_ms)
        sched.start()
        state.update(scheduler=sched, admission=AdmissionController(sched), ready=True)
        yield
        state["ready"] = False          # readiness fails first, so traffic stops arriving
        await sched.stop()              # then drain queued work

    app = FastAPI(title="Adaptive ML Inference Platform", version="0.2.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        if not state["ready"]:
            return JSONResponse({"status": "not ready"}, status_code=503)
        return {"status": "ready", "model": state["model"].name, "version": state["model"].version,
                "scheduler": state["scheduler"].policy}

    @app.get("/v1/models")
    async def list_models():
        if not state["ready"]:
            return {"models": []}
        m, s = state["model"], state["scheduler"]
        return {"models": [{
            "name": m.name, "version": m.version, "device": str(m.device),
            "test_accuracy": m.metadata.get("test_accuracy"),
            "scheduler": {"policy": s.policy, "max_batch_size": s.max_batch_size,
                          "max_wait_ms": s.max_wait_s * 1000, "queue_capacity": s.queue_capacity,
                          "queue_depth": s.queue_depth, "stats": s.stats},
        }]}

    @app.post("/v1/models/{name}/versions/{version}:predict", response_model=PredictResponse)
    async def predict(name: str, version: str, req: PredictRequest):
        arrival = time.perf_counter()
        if not state["ready"]:
            raise HTTPException(503, "model not ready")
        m: LoadedModel = state["model"]
        if (name, version) != (m.name, m.version):
            raise HTTPException(404, f"model {name}:{version} is not served here "
                                     f"(serving {m.name}:{m.version})")
        try:
            x = state["pre"].from_base64(req.image_b64)
        except Exception as exc:  # malformed base64 or not an image
            raise HTTPException(400, f"invalid image: {exc}") from exc

        ireq = InferenceRequest(
            request_id=uuid.uuid4().hex, model_name=m.name, model_version=m.version,
            arrival_time=arrival, deadline=deadlines.absolute_deadline(arrival, req.deadline_ms),
            input_data=x, input_length=1, future=asyncio.get_running_loop().create_future(),
        )
        decision = state["admission"].admit(ireq)
        if not decision.admitted:
            return JSONResponse({"detail": decision.reason}, status_code=429,
                                headers={"Retry-After": str(decision.retry_after_s)})

        try:
            res: InferenceResult = await ireq.future
        except DeadlineExceeded as exc:
            raise HTTPException(504, f"deadline exceeded: {exc}") from exc
        except SchedulerStopped as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, f"inference failed: {type(exc).__name__}") from exc
        done = time.perf_counter()

        classes = state["classes"]
        return PredictResponse(
            model=m.name, version=m.version, label=res.label,
            class_name=classes[res.label] if res.label < len(classes) else str(res.label),
            probabilities=[round(p, 6) for p in res.probabilities.tolist()],
            batch_size=res.batch_size, scheduler=state["scheduler"].policy,
            timing=Timing(queue_ms=(res.dispatch_time - arrival) * 1000,
                          execution_ms=res.execution_ms,
                          total_ms=(done - arrival) * 1000),
        )

    return app


# Module-level app for `uvicorn gateway.api:app`. Model loading happens at
# startup (lifespan), not at import, so importing this module stays cheap.
app = create_app()
