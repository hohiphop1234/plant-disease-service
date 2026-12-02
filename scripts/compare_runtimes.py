"""Compare PyTorch vs ONNX vs ONNX-INT8 on CPU: size, latency (p50/p95), accuracy.

All three runtimes get exactly the same preprocessed arrays (the serving preprocess),
so differences come from the runtime/quantization only.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.serving.predictor import preprocess
from src.training.metrics import summarize

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_samples(root: Path, classes: list[str]) -> list[tuple[Path, int]]:
    """(path, label) for every image under root/<class>/, labels indexed by `classes`."""
    idx = {c: i for i, c in enumerate(classes)}
    out = []
    for cls in sorted(d for d in root.iterdir() if d.is_dir() and d.name in idx):
        out += [(p, idx[cls.name]) for p in sorted(cls.iterdir()) if p.suffix.lower() in IMG_EXT]
    return out


def load(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as img:
        return preprocess(img, size)


def latency_stats(times_ms: list[float]) -> dict:
    return {
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "mean_ms": float(np.mean(times_ms)),
    }


def time_fn(fn, x: np.ndarray, runs: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t) * 1000)
    return times


def to_markdown(rows: dict, datasets: list[str]) -> str:
    head = "| Runtime | Size (MB) | p50 (ms) | p95 (ms) |"
    sep = "|---|---|---|---|"
    for ds in datasets:
        head += f" {ds} acc | {ds} F1 |"
        sep += "---|---|"
    head += " Agree w/ PyTorch |"
    sep += "---|"
    lines = [head, sep]
    for name, r in rows.items():
        line = f"| {name} | {r['size_mb']:.1f} | {r['p50_ms']:.1f} | {r['p95_ms']:.1f} |"
        for ds in datasets:
            line += f" {r[ds]['accuracy']:.4f} | {r[ds]['macro_f1']:.4f} |"
        line += f" {r['agreement']:.4f} |"
        lines.append(line)
    return "\n".join(lines)


def main(a) -> None:
    import onnxruntime as ort
    import torch

    from src.config import load_config
    from src.models.classifier import build_model

    torch.set_num_threads(a.threads)
    cfg = load_config(a.config)
    size = cfg["data"]["image_size"]
    data = Path(a.data)
    classes = sorted(d.name for d in (data / "plantvillage" / "train").iterdir() if d.is_dir())
    sets = {
        "plantvillage_test": list_samples(data / "plantvillage" / "test", classes),
        "plantdoc": list_samples(data / "plantdoc", classes),
    }

    model = build_model(cfg["model"]["name"], cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.eval()

    def torch_fn(x):
        with torch.inference_mode():
            return model(torch.from_numpy(x)).numpy()

    def ort_fn(path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return lambda x: sess.run(None, {name: x})[0]

    runtimes = {"PyTorch FP32": (torch_fn, a.weights), "ONNX FP32": (ort_fn(a.onnx), a.onnx)}
    if a.onnx_int8:
        runtimes["ONNX INT8"] = (ort_fn(a.onnx_int8), a.onnx_int8)

    # Accuracy: same batch goes through every runtime.
    preds = {n: {ds: [] for ds in sets} for n in runtimes}
    labels = {ds: [lbl for _, lbl in s] for ds, s in sets.items()}
    for ds, samples in sets.items():
        for i in range(0, len(samples), a.batch):
            chunk = samples[i : i + a.batch]
            x = np.concatenate([load(p, size) for p, _ in chunk])
            for n, (fn, _) in runtimes.items():
                preds[n][ds] += fn(x).argmax(1).tolist()
        print(f"{ds}: {len(samples)} images done")

    # Latency: batch 1 on one real image.
    x1 = load(sets["plantvillage_test"][0][0], size)
    rows = {}
    for n, (fn, path) in runtimes.items():
        all_pred = sum((preds[n][ds] for ds in sets), [])
        ref_pred = sum((preds["PyTorch FP32"][ds] for ds in sets), [])
        rows[n] = {
            "size_mb": os.path.getsize(path) / 1e6,
            **latency_stats(time_fn(fn, x1, a.runs, a.warmup)),
            **{ds: summarize(labels[ds], preds[n][ds]) for ds in sets},
            "agreement": float(np.mean(np.array(all_pred) == np.array(ref_pred))),
        }
        print(n, {k: v for k, v in rows[n].items() if k not in sets})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"threads": a.threads, "batch_latency": 1, "runs": a.runs, "cpu": os.cpu_count()}
    (out / "results.json").write_text(json.dumps({"meta": meta, "runtimes": rows}, indent=2))
    table = to_markdown(rows, list(sets))
    (out / "results.md").write_text(
        f"CPU, {a.threads} threads, batch 1 latency over {a.runs} runs ({a.warmup} warmup).\n\n"
        + table + "\n", encoding="utf-8",
    )
    print(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--weights", default="artifacts/model.pt")
    ap.add_argument("--onnx", default="artifacts/model.onnx")
    ap.add_argument("--onnx-int8", default="artifacts/model.int8.onnx")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports/week3")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    main(ap.parse_args())
