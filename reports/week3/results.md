# Week 3: PyTorch vs ONNX vs ONNX-INT8 (CPU)

Kaggle CPU notebook (4 vCPU), 4 threads, batch-1 latency over 200 runs after 20 warmup runs.
Weights: the week-2 model (Kaggle training Version 2). All three runtimes get the exact same
preprocessed arrays (the serving `preprocess`), so differences come from the runtime only.

| Runtime | Size (MB) | p50 (ms) | p95 (ms) | PV test acc | PV test F1 | PlantDoc acc | PlantDoc F1 | Agree w/ PyTorch |
|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 44.9 | 29.8 | 32.4 | 0.9987 | 0.9981 | 0.1949 | 0.1407 | 1.0000 |
| ONNX FP32 | 44.8 | 19.6 | 21.0 | 0.9987 | 0.9981 | 0.1949 | 0.1407 | 1.0000 |
| ONNX INT8 | 11.3 | 11.7 | 13.3 | 0.9982 | 0.9972 | 0.1949 | 0.1442 | 0.9914 |

- ONNX export check: max abs difference vs PyTorch on a random batch = 1.43e-06 (limit 1e-4).
- INT8: static QDQ, per-channel weights, calibrated on 304 PlantVillage val images (8 per class).
- ONNX FP32 is ~1.5x faster than PyTorch at p50 with identical predictions.
- INT8 is ~4x smaller and ~2.5x faster than PyTorch, losing 0.05 points of PV accuracy;
  it agrees with PyTorch on 99.1% of the 5,695 images.
- PyTorch accuracy here matches week 2 exactly, which confirms the serving preprocess
  (now BILINEAR resize) reproduces the training transform.
