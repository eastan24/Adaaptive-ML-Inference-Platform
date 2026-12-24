import numpy as np
import pytest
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
