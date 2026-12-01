"""Export the trained PyTorch model to ONNX and check it matches PyTorch (< 1e-4)."""
import argparse

import numpy as np
import onnxruntime as ort
import torch

from src.config import load_config
from src.models.classifier import build_model


def main(config: str, weights: str, out: str) -> None:
    cfg = load_config(config)
    size = cfg["data"]["image_size"]
    model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()

    x = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model, x, out, input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
    )

    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"input": x.numpy()})[0]
    with torch.no_grad():
        torch_out = model(x).numpy()
    diff = float(np.abs(onnx_out - torch_out).max())
    print(f"max abs diff: {diff:.2e}")
    assert diff < 1e-4, "ONNX output does not match PyTorch"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--weights", default="artifacts/model.pt")
    ap.add_argument("--out", default="artifacts/model.onnx")
    a = ap.parse_args()
    main(a.config, a.weights, a.out)
