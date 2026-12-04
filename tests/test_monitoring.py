import io
import json

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from scripts.drift_report import analyse, bucketize, z_score
from src.serving.app import create_app
from src.serving.monitoring import RollingRate


class FakeHeadPredictor:
    labels = ["healthy", "blight", "rust"]
    has_ood_head = True

    def __init__(self):
        self.scores = iter([-1.0, -9.0, -9.0, -1.0])

    def infer(self, image):
        return np.array([1.0, 3.0, 0.5], dtype=np.float32), next(self.scores)


CFG = {"model_version": "test", "max_upload_bytes": 100_000,
       "ood": {"method": "mahalanobis_l2", "threshold": -5.0}}


def png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (10, 120, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_rolling_rate_counts_and_time_window():
    t = [0.0]
    r = RollingRate(maxlen=3, clock=lambda: t[0])
    for flag in (True, False, True, True):
        r.add(flag)
        t[0] += 10
    assert r.last_n(3) == 2 / 3          # oldest event dropped (maxlen=3)
    assert r.since(15) == 1.0            # only the last event is within 15 s


def test_predictions_are_logged_without_filename_and_counted(tmp_path, monkeypatch):
    log = tmp_path / "pred.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    c = TestClient(create_app(FakeHeadPredictor(), dict(CFG)))
    for _ in range(4):
        r = c.post("/predict", files={"file": ("secret-farm-name.png", png(), "image/png")})
        assert r.headers["X-Request-ID"]
    c.post("/predict", files={"file": ("x.txt", b"nope", "text/plain")})

    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert [x["status"] for x in lines] == ["confident", "uncertain", "uncertain", "confident"]
    assert {"ts", "label", "confidence", "ood_score", "latency_ms", "image_w"} <= lines[0].keys()
    assert "secret-farm-name" not in log.read_text(encoding="utf-8")

    metrics = c.get("/metrics").text
    assert 'pds_predictions_total{status="uncertain"} 2.0' in metrics
    assert 'pds_request_errors_total{code="400"} 1.0' in metrics
    assert 'pds_uncertain_rate{window="last_100"} 0.5' in metrics

    summary = c.get("/monitoring/summary").json()
    assert summary["uncertain_rate"]["last_100"] == 0.5


def test_drift_report_flags_the_drifted_bucket():
    rows = [{"ts": "2026-01-01T00:00:00+00:00", "status": "confident", "confidence": 0.9,
             "latency_ms": 10.0}] * 100
    rows += [{"ts": "2026-01-01T01:00:00+00:00", "status": "uncertain", "confidence": 0.5,
              "latency_ms": 12.0}] * 30 + rows[:70]
    res = analyse(bucketize(rows, requests=100), baseline=0.05, z_alert=3.0)
    assert [r["alert"] for r in res] == [False, True]
    assert z_score(5, 100, 0.05) == 0
