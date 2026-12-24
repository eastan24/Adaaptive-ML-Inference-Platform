"""Inference HTTP API, the "FIFO, no batching" baseline.

Run:
    uvicorn gateway.api:app --port 8000
    (configure with env vars AIP_MODEL, AIP_MODEL_VERSION, AIP_DEVICE, AIP_CHECKPOINT_DIR)

Endpoints:
    GET  /healthz   liveness:  the process is up (Kubernetes liveness probe)
    GET  /readyz    readiness: model loaded and warmed up (Kubernetes readiness probe)
    GET  /v1/models
    POST /v1/models/{name}/versions/{version}:predict   body: {"image_b64": "<base64 PNG>"}

Concurrency model:
    The async event loop handles many connections at once, but every forward
    pass goes to ONE dedicated execution thread. Requests therefore run one at a
    time, in arrival order (FIFO), each as a batch of size 1.
    Why a separate thread? A forward pass is blocking, CPU/GPU-bound work. Run
    directly on the event loop, it would freeze all other connections. PyTorch
    releases Python's GIL inside its kernels, so the loop keeps serving I/O.
    Step 2 replaces "one request -> one forward pass" with a dynamic batcher.
"""

from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from runtime.model_loader import LoadedModel, load_model
from runtime.preprocessing import ImagePreprocessor
from runtime.torch_engine import TorchEngine


class PredictRequest(BaseModel):
    image_b64: str


class Timing(BaseModel):
    queue_ms: float       # waiting for the execution thread
    execution_ms: float   # forward pass
    total_ms: float       # server-side time from request parsed to response ready


class PredictResponse(BaseModel):
    model: str
    version: str
    label: int
    class_name: str
    probabilities: list[float]
    timing: Timing


def create_app(
    model_name: str | None = None,
    model_version: str | None = None,
    device: str | None = None,
    checkpoint_dir: str | None = None,
    loaded_model: LoadedModel | None = None,
) -> FastAPI:
    """Build the app. Tests pass `loaded_model` directly; production loads from disk."""
    model_name = model_name or os.getenv("AIP_MODEL", "cnn")
    model_version = model_version or os.getenv("AIP_MODEL_VERSION", "v1")
    device = device or os.getenv("AIP_DEVICE", "cpu")
    checkpoint_dir = checkpoint_dir or os.getenv("AIP_CHECKPOINT_DIR", "checkpoints")

    state: dict = {"ready": False}
    # max_workers=1 is what makes this server FIFO and single-request.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")

    def _load_and_warm() -> None:
        lm = loaded_model or load_model(model_name, model_version, device, Path(checkpoint_dir))
        engine = TorchEngine(lm)
        engine.warmup()
        state.update(model=lm, engine=engine,
                     pre=ImagePreprocessor.from_metadata(lm.metadata),
                     classes=lm.metadata.get("classes", []))
        state["ready"] = True

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load on the execution thread at startup. If loading fails, the
        # exception stops startup: a worker that can't load its model must never
        # report ready.
        await asyncio.get_running_loop().run_in_executor(executor, _load_and_warm)
        yield
        executor.shutdown(wait=True)  # finish in-flight work before exiting

    app = FastAPI(title="Adaptive ML Inference Platform", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        if not state["ready"]:
            return JSONResponse({"status": "loading"}, status_code=503)
        return {"status": "ready", "model": state["model"].name, "version": state["model"].version}

    @app.get("/v1/models")
    async def list_models():
        if not state["ready"]:
            return {"models": []}
        m = state["model"]
        return {"models": [{"name": m.name, "version": m.version, "device": str(m.device),
                            "test_accuracy": m.metadata.get("test_accuracy")}]}

    @app.post("/v1/models/{name}/versions/{version}:predict", response_model=PredictResponse)
    async def predict(name: str, version: str, req: PredictRequest):
        if not state["ready"]:
            raise HTTPException(503, "model not ready")
        m: LoadedModel = state["model"]
        if (name, version) != (m.name, m.version):
            raise HTTPException(404, f"model {name}:{version} is not served here "
                                     f"(serving {m.name}:{m.version})")
        t_arrival = time.perf_counter()
        try:
            x = state["pre"].from_base64(req.image_b64)
        except Exception as exc:  # malformed base64 or not an image
            raise HTTPException(400, f"invalid image: {exc}") from exc

        def run():
            t_start = time.perf_counter()
            return t_start, state["engine"].predict(x.unsqueeze(0))  # batch of 1

        t_start, result = await asyncio.get_running_loop().run_in_executor(executor, run)
        t_done = time.perf_counter()

        label = int(result.labels[0])
        classes = state["classes"]
        return PredictResponse(
            model=m.name, version=m.version, label=label,
            class_name=classes[label] if label < len(classes) else str(label),
            probabilities=[round(p, 6) for p in result.probabilities[0].tolist()],
            timing=Timing(queue_ms=(t_start - t_arrival) * 1000,
                          execution_ms=result.execution_ms,
                          total_ms=(t_done - t_arrival) * 1000),
        )

    return app


# Module-level app for `uvicorn gateway.api:app`. Model loading happens at
# startup (lifespan), not at import, so importing this module stays cheap.
app = create_app()
