import json
from typing import Protocol

import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Predictor(Protocol):
    labels: list[str]

    def logits(self, image: Image.Image) -> np.ndarray:
        """Return a 1-D array of class logits."""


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
        with open(labels_path, encoding="utf-8") as f:
            self.labels = json.load(f)

    def logits(self, image: Image.Image) -> np.ndarray:
        out = self.session.run(None, {self.input_name: preprocess(image, self.size)})[0]
        return out[0]
