"""Export the trained PyTorch model to ONNX and check it matches PyTorch (max abs diff < atol)."""
import argparse

import numpy as np
import onnxruntime as ort
import torch

from src.config import load_config
from src.models.classifier import build_model


def export(model: torch.nn.Module, out: str, size: int) -> None:
    x = torch.randn(1, 3, size, size)
    kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        # Classic TorchScript exporter: stable output, no onnxscript dependency.
        torch.onnx.export(model, x, out, dynamo=False, **kwargs)
    except TypeError:  # older torch without the `dynamo` argument
        torch.onnx.export(model, x, out, **kwargs)


def max_abs_diff(model: torch.nn.Module, onnx_path: str, size: int, batch: int = 4) -> float:
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    x = torch.randn(batch, 3, size, size, generator=torch.Generator().manual_seed(0))
    onnx_out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    with torch.no_grad():
        torch_out = model(x).numpy()
    return float(np.abs(onnx_out - torch_out).max())


def main(config: str, weights: str, out: str, atol: float) -> None:
    cfg = load_config(config)
    size = cfg["data"]["image_size"]
    model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()

    export(model, out, size)
    diff = max_abs_diff(model, out, size)
    print(f"ONNX vs PyTorch max abs diff: {diff:.2e} (atol {atol:.0e})")
    if diff >= atol:
        raise SystemExit("ONNX output does not match PyTorch")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--weights", default="artifacts/model.pt")
    ap.add_argument("--out", default="artifacts/model.onnx")
    ap.add_argument("--atol", type=float, default=1e-4)
    a = ap.parse_args()
    main(a.config, a.weights, a.out, a.atol)
