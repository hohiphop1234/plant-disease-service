import io
import os
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from src.config import load_config
from src.ood.scores import energy_score, msp_score, softmax
from src.serving.predictor import OnnxPredictor, Predictor
from src.serving.schemas import HealthResponse, ModelInfo, PredictResponse, TopK

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


def create_app(predictor: Predictor | None = None, cfg: dict | None = None) -> FastAPI:
    cfg = cfg or load_config(os.getenv("SERVING_CONFIG", "configs/serving.yaml"))
    if predictor is None:
        predictor = OnnxPredictor(cfg["model_path"], cfg["labels_path"], cfg["image_size"])

    ood_cfg = cfg["ood"]
    scorer = energy_score if ood_cfg["method"] == "energy" else msp_score
    app = FastAPI(title="Plant Disease Service")

    @app.get("/health", response_model=HealthResponse)
    def health():
        return {"status": "ok"}

    @app.get("/model-info", response_model=ModelInfo)
    def model_info():
        return {
            "model_version": str(cfg.get("model_version", "unknown")),
            "num_classes": len(predictor.labels),
            "ood_method": ood_cfg["method"],
            "ood_threshold": ood_cfg["threshold"],
        }

    @app.post("/predict", response_model=PredictResponse)
    async def predict(file: Annotated[UploadFile, File()]):
        data = await file.read(cfg["max_upload_bytes"] + 1)
        if len(data) > cfg["max_upload_bytes"]:
            raise HTTPException(413, "File too large")
        try:
            image = Image.open(io.BytesIO(data))
            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(415, "Unsupported image format")
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(400, "File is not a valid image") from exc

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
