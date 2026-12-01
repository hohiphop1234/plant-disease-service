from typing import Literal

from pydantic import BaseModel


class TopK(BaseModel):
    label: str
    confidence: float


class PredictResponse(BaseModel):
    label: str
    confidence: float
    top3: list[TopK]
    ood_score: float
    status: Literal["confident", "uncertain"]


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ModelInfo(BaseModel):
    model_version: str
    num_classes: int
    ood_method: str
    ood_threshold: float | None
