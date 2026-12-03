import hashlib
import io
import os
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from src.config import load_config
from src.ood.scores import energy_score, msp_score, softmax
from src.serving.predictor import OnnxPredictor, Predictor
from src.serving.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    PredictResponse,
    TopK,
)

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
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

    ood_cfg = cfg["ood"]
    scorer = energy_score if ood_cfg["method"] == "energy" else msp_score
    max_bytes = cfg["max_upload_bytes"]
    max_pixels = cfg.get("max_image_pixels", 40_000_000)
    info = ModelInfo(
        model_version=str(cfg.get("model_version", "unknown")),
        model_file=Path(cfg.get("model_path", "unknown")).name,
        model_sha256=file_sha256(cfg.get("model_path", "")),
        num_classes=len(predictor.labels),
        image_size=cfg.get("image_size", 224),
        ood_method=ood_cfg["method"],
        ood_threshold=ood_cfg["threshold"],
        max_upload_bytes=max_bytes,
    )
    app = FastAPI(title="Plant Disease Service", version=info.model_version)

    @app.get("/health", response_model=HealthResponse)
    def health():
        return {"status": "ok"}

    @app.get("/model-info", response_model=ModelInfo)
    def model_info():
        return info

    @app.post("/predict", response_model=PredictResponse, responses=ERRORS)
    async def predict(
        file: Annotated[UploadFile, File(description="JPEG, PNG or WEBP leaf photo")],
    ):
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"File too large (max {max_bytes} bytes)")
        image = decode_image(data, max_pixels)

        logits = predictor.logits(image)
        probs = softmax(logits)
        top = np.argsort(probs)[::-1][:3]
        score = float(scorer(logits))
        threshold = ood_cfg["threshold"]
        uncertain = threshold is not None and score < threshold
        return PredictResponse(
            label=predictor.labels[top[0]],
            confidence=float(probs[top[0]]),
            top3=[TopK(label=predictor.labels[i], confidence=float(probs[i])) for i in top],
            ood_score=score,
            status="uncertain" if uncertain else "confident",
        )

    return app
