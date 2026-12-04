"""Request logging and metrics.

- One JSON line per prediction (stdout, and optionally a JSONL file). Never the image, never
  the uploaded filename: only time, request id, label, confidence, ood_score, status, latency,
  image size.
- Prometheus metrics at /metrics, including the share of `uncertain` answers over the last
  N requests and the last few minutes. A rising uncertain rate means incoming photos look
  less and less like the training data: a cheap drift signal that needs no labels.
"""
import json
import logging
import sys
import time
import uuid
from collections import deque
from datetime import datetime, timezone

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

LATENCY_BUCKETS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
CONFIDENCE_BUCKETS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)


class RollingRate:
    """Share of True flags among the last `maxlen` events and within a time window."""

    def __init__(self, maxlen: int, clock=time.time):
        self.events: deque[tuple[float, bool]] = deque(maxlen=maxlen)
        self.clock = clock

    def add(self, flag: bool) -> None:
        self.events.append((self.clock(), flag))

    def last_n(self, n: int) -> float | None:
        recent = list(self.events)[-n:]
        return sum(f for _, f in recent) / len(recent) if recent else None

    def since(self, seconds: float) -> float | None:
        cutoff = self.clock() - seconds
        recent = [f for t, f in self.events if t >= cutoff]
        return sum(recent) / len(recent) if recent else None

    def per_bucket(self, bucket_s: int, n_buckets: int) -> list[dict]:
        """Uncertain rate per time bucket (oldest first) for the summary endpoint."""
        now = self.clock()
        out = []
        for i in range(n_buckets, 0, -1):
            lo, hi = now - i * bucket_s, now - (i - 1) * bucket_s
            flags = [f for t, f in self.events if lo <= t < hi]
            out.append({
                "start": datetime.fromtimestamp(lo, timezone.utc).isoformat(timespec="seconds"),
                "requests": len(flags),
                "uncertain_rate": sum(flags) / len(flags) if flags else None,
            })
        return out


class Monitor:
    def __init__(self, model_version: str, ood_method: str, log_path: str | None = None,
                 window: int = 1000, time_window_s: int = 900, clock=time.time):
        self.model_version = model_version
        self.time_window_s = time_window_s
        self.rate = RollingRate(window, clock)
        self.window = window
        self.started = clock()
        self.clock = clock

        self.registry = CollectorRegistry()
        r = self.registry
        self.predictions = Counter("pds_predictions_total", "Predictions by OOD status",
                                   ["status"], registry=r)
        self.labels = Counter("pds_predicted_label_total", "Predicted label by OOD status",
                              ["label", "status"], registry=r)
        self.errors = Counter("pds_request_errors_total", "Rejected /predict requests",
                              ["code"], registry=r)
        self.latency = Histogram("pds_predict_latency_seconds", "Decode + inference time",
                                 buckets=LATENCY_BUCKETS, registry=r)
        self.confidence = Histogram("pds_confidence", "Top-1 softmax confidence",
                                    buckets=CONFIDENCE_BUCKETS, registry=r)
        self.uncertain_rate = Gauge("pds_uncertain_rate", "Share of uncertain answers",
                                    ["window"], registry=r)
        Gauge("pds_model_info", "Deployed model", ["version", "ood_method"],
              registry=r).labels(model_version, ood_method).set(1)

        self.log = logging.getLogger(f"pds.requests.{uuid.uuid4().hex[:6]}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(logging.Formatter("%(message)s"))
        self.log.addHandler(stream)
        if log_path:
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(message)s"))
            self.log.addHandler(fh)

    def record(self, *, label: str, confidence: float, ood_score: float, status: str,
               latency_s: float, width: int, height: int) -> str:
        request_id = uuid.uuid4().hex[:12]
        uncertain = status == "uncertain"
        self.predictions.labels(status).inc()
        self.labels.labels(label, status).inc()
        self.latency.observe(latency_s)
        self.confidence.observe(confidence)
        self.rate.add(uncertain)
        self._update_rates()
        ts = datetime.fromtimestamp(self.clock(), timezone.utc)
        self.log.info(json.dumps({
            "ts": ts.isoformat(timespec="milliseconds"),
            "request_id": request_id,
            "model_version": self.model_version,
            "label": label,
            "confidence": round(confidence, 4),
            "ood_score": round(ood_score, 3),
            "status": status,
            "latency_ms": round(latency_s * 1000, 2),
            "image_w": width,
            "image_h": height,
        }))
        return request_id

    def record_error(self, code: int) -> None:
        self.errors.labels(str(code)).inc()

    def _update_rates(self) -> None:
        windows = (
            ("last_100", self.rate.last_n(100)),
            (f"last_{self.window}", self.rate.last_n(self.window)),
            (f"last_{self.time_window_s // 60}m", self.rate.since(self.time_window_s)),
        )
        for name, value in windows:
            if value is not None:
                self.uncertain_rate.labels(name).set(value)

    def metrics(self) -> bytes:
        return generate_latest(self.registry)

    def summary(self, bucket_s: int = 60, n_buckets: int = 30) -> dict:
        total = len(self.rate.events)
        return {
            "model_version": self.model_version,
            "uptime_s": round(self.clock() - self.started, 1),
            "requests_in_window": total,
            "uncertain_rate": {
                "last_100": self.rate.last_n(100),
                f"last_{self.window}": self.rate.last_n(self.window),
                f"last_{self.time_window_s // 60}m": self.rate.since(self.time_window_s),
            },
            "timeline": self.rate.per_bucket(bucket_s, n_buckets),
        }
