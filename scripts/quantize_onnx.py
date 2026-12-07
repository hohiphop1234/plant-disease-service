"""Static INT8 quantization of the ONNX model, calibrated on PlantVillage val images."""
import argparse
import random
import tempfile
from pathlib import Path

from PIL import Image

from src.serving.predictor import preprocess

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def calibration_images(root: Path, per_class: int, seed: int) -> list[Path]:
    rng = random.Random(seed)
    picked = []
    for cls in sorted(d for d in root.iterdir() if d.is_dir()):
        imgs = sorted(p for p in cls.iterdir() if p.suffix.lower() in IMG_EXT)
        picked += rng.sample(imgs, min(per_class, len(imgs)))
    return picked


def make_reader(paths: list[Path], input_name: str, size: int):
    from onnxruntime.quantization import CalibrationDataReader

    class ImageReader(CalibrationDataReader):
        def __init__(self):
            self.paths = iter(paths)

        def get_next(self):
            p = next(self.paths, None)
            if p is None:
                return None
            with Image.open(p) as img:
                return {input_name: preprocess(img, size)}

    return ImageReader()


def quantize(model: str, out: str, calib: str | list[str], per_class: int = 8, size: int = 224,
             seed: int = 42, op_types: list[str] | None = None) -> None:
    """Static QDQ INT8. `op_types` limits which ops are quantized (e.g. ["Conv"] keeps the
    Mahalanobis MatMuls of the OOD head in FP32)."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    src = model
    try:  # recommended shape inference / graph cleanup before quantizing
        from onnxruntime.quantization.shape_inference import quant_pre_process

        tmp = str(Path(tempfile.gettempdir()) / "model.pre.onnx")
        quant_pre_process(model, tmp)
        src = tmp
    except Exception as exc:  # noqa: BLE001 - optional step
        print(f"quant_pre_process skipped: {exc}")

    input_name = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).get_inputs()[0].name
    roots = [calib] if isinstance(calib, str) else calib
    paths = [p for r in roots for p in calibration_images(Path(r), per_class, seed)]
    print(f"Calibrating on {len(paths)} images")
    quantize_static(
        src,
        out,
        make_reader(paths, input_name, size),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=op_types,
    )
    print(f"Wrote {out}")


def main(a) -> None:
    quantize(a.model, a.out, a.calib, a.per_class, a.size, a.seed, a.op_types)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/model.onnx")
    ap.add_argument("--out", default="artifacts/model.int8.onnx")
    ap.add_argument("--calib", default="data/plantvillage/val")
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--op-types", nargs="*", default=None, help="e.g. Conv (default: all)")
    main(ap.parse_args())
