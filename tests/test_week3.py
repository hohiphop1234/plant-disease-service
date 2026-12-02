from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.compare_runtimes import latency_stats, list_samples, to_markdown
from scripts.quantize_onnx import calibration_images
from src.serving.predictor import preprocess


def make_images(folder: Path, n: int) -> None:
    folder.mkdir(parents=True)
    for i in range(n):
        Image.new("RGB", (8, 8), (i, 2 * i, 3 * i)).save(folder / f"{i}.png")


def test_list_samples_uses_given_class_order_and_skips_unknown(tmp_path):
    make_images(tmp_path / "B", 2)
    make_images(tmp_path / "A", 1)
    make_images(tmp_path / "Z", 1)
    samples = list_samples(tmp_path, ["B", "A"])
    assert sorted(lbl for _, lbl in samples) == [0, 0, 1]
    assert all(p.parent.name in {"A", "B"} for p, _ in samples)


def test_calibration_images_seeded_and_capped(tmp_path):
    make_images(tmp_path / "A", 10)
    make_images(tmp_path / "B", 3)
    a = calibration_images(tmp_path, per_class=5, seed=1)
    b = calibration_images(tmp_path, per_class=5, seed=1)
    assert a == b and len(a) == 8


def test_latency_stats():
    s = latency_stats([1.0] * 95 + [10.0] * 5)
    assert s["p50_ms"] == 1.0 and s["p95_ms"] >= 1.0


def test_markdown_table_has_all_runtimes():
    m = {"accuracy": 0.9, "macro_f1": 0.8, "n": 10}
    row = {"size_mb": 1, "p50_ms": 2, "p95_ms": 3, "agreement": 1.0, "pv": m}
    md = to_markdown({"PyTorch FP32": row, "ONNX INT8": row}, ["pv"])
    assert "PyTorch FP32" in md and "ONNX INT8" in md and "pv acc" in md


def test_preprocess_matches_torchvision_eval_transform():
    pytest.importorskip("torchvision")
    from src.data.dataset import build_transform

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (300, 260, 3), dtype=np.uint8))
    ours = preprocess(img, 224)[0]
    ref = build_transform(224, train=False)(img).numpy()
    assert np.abs(ours - ref).max() < 1e-5
