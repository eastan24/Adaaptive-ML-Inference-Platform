import dataclasses
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from gateway.api import create_app
from runtime.preprocessing import pil_to_base64_png


@pytest.fixture
def client(random_model):
    # Entering the context manager runs the app's startup (load + warm-up).
    with TestClient(create_app(loaded_model=random_model)) as c:
        yield c


def _random_png_b64() -> str:
    rng = np.random.default_rng(0)
    return pil_to_base64_png(Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)))


def test_health_and_readiness(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    r = client.get("/readyz")
    assert r.status_code == 200 and r.json()["status"] == "ready"


def test_predict_returns_label_and_timing(client):
    r = client.post("/v1/models/cnn/versions/test:predict", json={"image_b64": _random_png_b64()})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "cnn" and body["version"] == "test"
    assert 0 <= body["label"] < 10
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-3
    assert body["timing"]["execution_ms"] > 0


def test_unknown_model_version_is_404(client):
    r = client.post("/v1/models/cnn/versions/v999:predict", json={"image_b64": _random_png_b64()})
    assert r.status_code == 404


def test_bad_image_is_400(client):
    r = client.post("/v1/models/cnn/versions/test:predict", json={"image_b64": "not-an-image"})
    assert r.status_code == 400


# ── Step 2: batching, backpressure and deadlines over HTTP ─────────────────────
def _png_b64(seed: int) -> str:
    rng = np.random.default_rng(seed)
    return pil_to_base64_png(Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)))


def _concurrent_posts(client, bodies, workers=16):
    url = "/v1/models/cnn/versions/test:predict"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda b: client.post(url, json=b), bodies))


def test_dynamic_scheduler_batches_concurrent_requests(random_model):
    app = create_app(loaded_model=random_model, scheduler="dynamic",
                     max_batch_size=16, max_wait_ms=50)
    with TestClient(app) as c:
        rs = _concurrent_posts(c, [{"image_b64": _png_b64(i)} for i in range(16)])
    assert all(r.status_code == 200 for r in rs)
    assert max(r.json()["batch_size"] for r in rs) > 1
    assert all(r.json()["scheduler"] == "dynamic" for r in rs)


def test_batched_server_returns_same_answers_as_fifo_server(random_model):
    """The equivalence rule, end to end: batching must not change predictions."""
    bodies = [{"image_b64": _png_b64(i)} for i in range(12)]
    with TestClient(create_app(loaded_model=random_model, scheduler="fifo")) as c:
        fifo = [r.json() for r in _concurrent_posts(c, bodies)]
    with TestClient(create_app(loaded_model=random_model, scheduler="dynamic",
                               max_batch_size=16, max_wait_ms=50)) as c:
        batched = [r.json() for r in _concurrent_posts(c, bodies)]
    assert max(b["batch_size"] for b in batched) > 1     # batching really happened
    for f, b in zip(fifo, batched):
        assert f["label"] == b["label"]
        np.testing.assert_allclose(f["probabilities"], b["probabilities"], atol=1e-4)


class _SlowModule(torch.nn.Module):
    """Wraps a model and adds 200 ms per forward pass, to force a queue to build."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        time.sleep(0.2)
        return self.inner(x)


def test_full_queue_returns_429_with_retry_after(random_model):
    slow = dataclasses.replace(random_model, module=_SlowModule(random_model.module))
    app = create_app(loaded_model=slow, scheduler="fifo", queue_capacity=2,
                     default_deadline_ms=10_000)
    with TestClient(app) as c:
        rs = _concurrent_posts(c, [{"image_b64": _png_b64(i)} for i in range(10)], workers=10)
    codes = [r.status_code for r in rs]
    assert 429 in codes and 200 in codes
    rejected = next(r for r in rs if r.status_code == 429)
    assert rejected.headers["retry-after"] == "1"


def test_request_that_misses_its_deadline_in_queue_gets_504(random_model):
    slow = dataclasses.replace(random_model, module=_SlowModule(random_model.module))
    app = create_app(loaded_model=slow, scheduler="fifo", queue_capacity=16)
    with TestClient(app) as c:
        # Each forward pass takes 200 ms, so with a 50 ms budget, requests behind
        # the first one expire in the queue.
        rs = _concurrent_posts(c, [{"image_b64": _png_b64(i), "deadline_ms": 50} for i in range(4)],
                               workers=4)
    assert 504 in [r.status_code for r in rs]


def test_invalid_deadline_is_rejected(client):
    r = client.post("/v1/models/cnn/versions/test:predict",
                    json={"image_b64": _random_png_b64(), "deadline_ms": -5})
    assert r.status_code == 422
