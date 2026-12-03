from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TopK(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)


class PredictResponse(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    top3: list[TopK]
    ood_score: float
    status: Literal["confident", "uncertain"]


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    model_file: str
    model_sha256: str | None
    num_classes: int
    image_size: int
    ood_method: str
    ood_threshold: float | None
    max_upload_bytes: int


class ErrorResponse(BaseModel):
    detail: str
