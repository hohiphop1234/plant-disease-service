import json
from typing import Protocol

import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Predictor(Protocol):
    labels: list[str]
    has_ood_head: bool

    def infer(self, image: Image.Image) -> tuple[np.ndarray, float | None]:
        """Return (1-D class logits, OOD score from the model's own head or None)."""


def preprocess(image: Image.Image, size: int) -> np.ndarray:
    # BILINEAR matches torchvision.transforms.Resize on PIL images used in training.
    img = image.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


class OnnxPredictor:
    def __init__(self, model_path: str, labels_path: str, image_size: int = 224):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = image_size
        # Models exported by scripts/ood_week8.py have a 2nd output "ood_score".
        self.has_ood_head = len(self.session.get_outputs()) > 1
        with open(labels_path, encoding="utf-8") as f:
            self.labels = json.load(f)

    def infer(self, image: Image.Image) -> tuple[np.ndarray, float | None]:
        outs = self.session.run(None, {self.input_name: preprocess(image, self.size)})
        head = float(outs[1][0]) if self.has_ood_head else None
        return outs[0][0], head
