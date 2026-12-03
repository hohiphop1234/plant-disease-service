import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.serving.app import create_app

CFG = {
    "model_version": "test",
    "max_upload_bytes": 100_000,
    "ood": {"method": "energy", "threshold": None},
}


class FakePredictor:
    labels = ["healthy", "blight", "rust"]

    def logits(self, image):
        return np.array([1.0, 3.0, 0.5], dtype=np.float32)


@pytest.fixture
def client():
    return TestClient(create_app(FakePredictor(), dict(CFG)))


def png_bytes(size=(32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (10, 120, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["model_version"] == "test"
    assert body["num_classes"] == 3
    assert body["max_upload_bytes"] == CFG["max_upload_bytes"]


def test_predict_unsupported_format(client):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="BMP")
    r = client.post("/predict", files={"file": ("a.bmp", buf.getvalue(), "image/bmp")})
    assert r.status_code == 415


def test_predict_too_many_pixels():
    c = TestClient(create_app(FakePredictor(), {**CFG, "max_image_pixels": 100}))
    r = c.post("/predict", files={"file": ("a.png", png_bytes((20, 20)), "image/png")})
    assert r.status_code == 413


def test_predict_empty_file(client):
    r = client.post("/predict", files={"file": ("a.png", b"", "image/png")})
    assert r.status_code == 400


def test_predict_missing_file(client):
    assert client.post("/predict").status_code == 422


def test_top3_sorted_and_probabilities(client):
    body = client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")}).json()
    confs = [t["confidence"] for t in body["top3"]]
    assert confs == sorted(confs, reverse=True)
    assert body["confidence"] == confs[0]


def test_predict_valid_image(client):
    r = client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "blight"
    assert len(body["top3"]) == 3
    assert body["status"] == "confident"


def test_predict_not_an_image(client):
    r = client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_predict_too_large(client):
    r = client.post("/predict", files={"file": ("a.png", b"0" * 200_000, "image/png")})
    assert r.status_code == 413


def test_uncertain_when_below_threshold():
    cfg = {**CFG, "ood": {"method": "energy", "threshold": 100.0}}
    c = TestClient(create_app(FakePredictor(), cfg))
    r = c.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.json()["status"] == "uncertain"
