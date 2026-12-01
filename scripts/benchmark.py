"""CPU latency benchmark (p50/p95) and model size for an ONNX model."""
import argparse
import os
import time

import numpy as np
import onnxruntime as ort


def main(model: str, size: int, runs: int, warmup: int) -> None:
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.randn(1, 3, size, size).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {name: x})
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t) * 1000)
    mb = os.path.getsize(model) / 1e6
    print(f"{model}: size={mb:.1f}MB p50={np.percentile(times, 50):.1f}ms "
          f"p95={np.percentile(times, 95):.1f}ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/model.onnx")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    a = ap.parse_args()
    main(a.model, a.size, a.runs, a.warmup)
