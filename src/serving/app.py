import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

from src.config import load_config
from src.ood.scores import energy_score, msp_score, softmax
from src.serving.monitoring import Monitor
from src.serving.predictor import OnnxPredictor, Predictor
from src.serving.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    PredictResponse,
    TopK,
)

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
# Logit-based scores are computed here; None = taken from the model's own OOD head.
OOD_METHODS = {"msp": msp_score, "energy": energy_score, "mahalanobis_l2": None}
ERRORS = {
    400: {"model": ErrorResponse, "description": "Not a valid image"},
    413: {"model": ErrorResponse, "description": "File or image too large"},
    415: {"model": ErrorResponse, "description": "Unsupported image format"},
}


def file_sha256(path: str) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def load_serving_config() -> dict:
    cfg = load_config(os.getenv("SERVING_CONFIG", "configs/serving.yaml"))
    cfg["model_path"] = os.getenv("MODEL_PATH", cfg["model_path"])
    cfg["labels_path"] = os.getenv("LABELS_PATH", cfg["labels_path"])
    return cfg


def resolve_ood(cfg: dict, has_ood_head: bool) -> tuple[str, float | None]:
    """OOD method and threshold. A threshold file written next to the model by
    scripts/ood_week8.py (cfg ood.threshold_path) takes precedence over the YAML values."""
    ood = cfg["ood"]
    method, threshold = ood["method"], ood.get("threshold")
    path = os.getenv("OOD_THRESHOLD_PATH", ood.get("threshold_path") or "")
    if path and Path(path).is_file():
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        method, threshold = spec["method"], spec["threshold"]
    if method not in OOD_METHODS:
        raise ValueError(f"Unknown OOD method {method!r}; use one of {sorted(OOD_METHODS)}")
    if OOD_METHODS[method] is None and not has_ood_head:
        raise RuntimeError(f"OOD method {method!r} needs a model with an 'ood_score' output")
    return method, threshold


def decode_image(data: bytes, max_pixels: int) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image has too many pixels") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, "File is not a valid image") from exc
    if image.format not in ALLOWED_FORMATS:
        raise HTTPException(415, f"Unsupported image format; use {sorted(ALLOWED_FORMATS)}")
    if image.width * image.height > max_pixels:
        raise HTTPException(413, "Image has too many pixels")
    try:
        image.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "File is not a valid image") from exc
    return image


def create_app(predictor: Predictor | None = None, cfg: dict | None = None) -> FastAPI:
    cfg = cfg or load_serving_config()
    if predictor is None:
        predictor = OnnxPredictor(cfg["model_path"], cfg["labels_path"], cfg["image_size"])

    ood_method, threshold = resolve_ood(cfg, getattr(predictor, "has_ood_head", False))
    scorer = OOD_METHODS[ood_method]
    max_bytes = cfg["max_upload_bytes"]
    max_pixels = cfg.get("max_image_pixels", 40_000_000)
    info = ModelInfo(
        model_version=str(cfg.get("model_version", "unknown")),
        model_file=Path(cfg.get("model_path", "unknown")).name,
        model_sha256=file_sha256(cfg.get("model_path", "")),
        num_classes=len(predictor.labels),
        image_size=cfg.get("image_size", 224),
        ood_method=ood_method,
        ood_threshold=threshold,
        max_upload_bytes=max_bytes,
    )
    app = FastAPI(title="Plant Disease Service", version=info.model_version)
    monitor = Monitor(info.model_version, ood_method,
                      log_path=os.getenv("PREDICTION_LOG", cfg.get("prediction_log")))
    app.state.monitor = monitor

    @app.middleware("http")
    async def count_errors(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/predict" and response.status_code >= 400:
            monitor.record_error(response.status_code)
        return response

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(monitor.metrics(), media_type="text/plain; version=0.0.4")

    @app.get("/monitoring/summary")
    def monitoring_summary():
        """Uncertain rate over recent requests and a per-minute timeline (drift signal)."""
        return monitor.summary()

    @app.get("/health", response_model=HealthResponse)
    def health():
        return {"status": "ok"}

    @app.get("/model-info", response_model=ModelInfo)
    def model_info():
        return info

    def predict_image(image: Image.Image, start: float | None = None
                      ) -> tuple[PredictResponse, str]:
        """Classify + OOD-check one decoded image and log it. Shared by the REST API and
        the Gradio UI so both give identical answers and both show up in the metrics."""
        start = time.perf_counter() if start is None else start
        logits, head_score = predictor.infer(image)
        probs = softmax(logits)
        top = np.argsort(probs)[::-1][:3]
        score = head_score if scorer is None else float(scorer(logits))
        uncertain = threshold is not None and score < threshold
        result = PredictResponse(
            label=predictor.labels[top[0]],
            confidence=float(probs[top[0]]),
            top3=[TopK(label=predictor.labels[i], confidence=float(probs[i])) for i in top],
            ood_score=score,
            status="uncertain" if uncertain else "confident",
        )
        request_id = monitor.record(
            label=result.label, confidence=result.confidence, ood_score=score,
            status=result.status, latency_s=time.perf_counter() - start,
            width=image.width, height=image.height,
        )
        return result, request_id

    app.state.predict_image = predict_image
    app.state.info = info

    @app.post("/predict", response_model=PredictResponse, responses=ERRORS)
    async def predict(
        response: Response,
        file: Annotated[UploadFile, File(description="JPEG, PNG or WEBP leaf photo")],
    ):
        start = time.perf_counter()
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"File too large (max {max_bytes} bytes)")
        # Decoding and ONNX inference are CPU-bound: run them in the threadpool so the event
        # loop keeps accepting requests (ONNX Runtime releases the GIL while it computes).
        result, response.headers["X-Request-ID"] = await run_in_threadpool(
            lambda: predict_image(decode_image(data, max_pixels), start))
        return result

    return app
