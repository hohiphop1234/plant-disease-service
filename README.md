# Plant Disease Service

[![CI](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/ci.yml/badge.svg)](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/ci.yml)
[![Docker image size](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/docker-size.yml/badge.svg)](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/docker-size.yml)

Plant disease classifier served via FastAPI + ONNX Runtime, with out-of-distribution
(OOD) detection so the service answers "uncertain" on field images unlike PlantVillage.

> Status: week 6 of the 12-week plan (training, PV vs PD evaluation, ONNX + INT8, REST API, Docker, CI/CD, OOD methods + OOD in the API, monitoring, public demo done). Sections below are filled in as the plan progresses.

## 1. Problem
A classifier trained on PlantVillage (lab photos, plain background) does well on PlantVillage test images
but collapses on PlantDoc (real field photos) for the same classes:

| Dataset | N | Accuracy | Macro-F1 |
|---|---|---|---|
| PlantVillage test | 5459 | 0.9987 | 0.9981 |
| PlantDoc (field) | 236 | 0.1949 | 0.1407 |

ResNet18, 8 epochs, cosine LR, best checkpoint on PlantVillage val; details in [reports/week2/results.md](reports/week2/results.md).

## 2. Architecture
_TBD (week 11)._

## 3. Results
- PV vs PD: see section 1 and [reports/week2](reports/week2/).
- Inference on CPU (4 threads, batch 1), details in [reports/week3](reports/week3/results.md):

  | Runtime | Size (MB) | p50 (ms) | p95 (ms) | PV test acc | Agree w/ PyTorch |
  |---|---|---|---|---|---|
  | PyTorch FP32 | 44.9 | 29.8 | 32.4 | 0.9987 | 1.0000 |
  | ONNX FP32 | 44.8 | 19.6 | 21.0 | 0.9987 | 1.0000 |
  | ONNX INT8 | 11.3 | 11.7 | 13.3 | 0.9982 | 0.9914 |

- OOD detection, ID = PlantVillage test, OOD = all 2,578 PlantDoc photos
  ([reports/week7](reports/week7/results.md)):

  | Method | AUROC | FPR@95TPR |
  |---|---|---|
  | MSP | 0.9886 | 0.0337 |
  | Energy | 0.9887 | 0.0376 |
  | Mahalanobis (features) | 0.9963 | 0.0097 |
  | Mahalanobis (L2-norm features) | **0.9988** | **0.0043** |

  Caveat: part of this is "lab photo vs field photo"; see the report.
- Deployed OOD check (INT8 model + Mahalanobis head, threshold set on PV **val** for 95% acceptance,
  [reports/week8](reports/week8/results.md)):

  | Held-out set | Flagged `uncertain` |
  |---|---|
  | PlantVillage test (should pass) | 4.5% |
  | PlantDoc field photos | 99.5% |
  | Synthetic shapes / noise | 100% |
  | CIFAR-10 (no plants) | 100% |

  The few field photos that pass are right 64% of the time vs 13% for the ones flagged.
  Trade-off: a field photo can be flagged even when the label is right (spot check in the report).

## 4. Demo

**https://huggingface.co/spaces/hovip1285/plant-disease-service**: upload a leaf photo; field photos,
other plants and non-leaf images get "uncertain". The same Space serves the REST API under `/api`:

```bash
curl -F "file=@leaf.jpg" https://hovip1285-plant-disease-service.hf.space/api/predict
```

Deployment, checks and cloud latency (p50 ~0.9 s end to end, ~66 ms server-side): [reports/week10](reports/week10/results.md).

## 5. Run

### API (ONNX Runtime only, no PyTorch)

```bash
pip install -r requirements-serving.txt
# put model_ood.int8.onnx + ood_threshold.json in artifacts/ (or set MODEL_PATH / OOD_THRESHOLD_PATH)
uvicorn src.serving.main:app --port 8000
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | multipart field `file` (JPEG/PNG/WEBP, max 5 MB) -> label, confidence, top-3, `ood_score`, `status` |
| `GET /health` | liveness check |
| `GET /model-info` | model version, file, sha256, classes, OOD settings |
| `GET /docs` | interactive OpenAPI docs |

```bash
curl -F "file=@leaf.jpg" http://localhost:8000/predict
```

```json
{"label": "Soybean___healthy", "confidence": 0.856,
 "top3": [{"label": "Soybean___healthy", "confidence": 0.856}, "..."],
 "ood_score": -3407.6, "status": "uncertain"}
```

Errors: 400 not an image, 413 file/image too large, 415 unsupported format, 422 missing file.
Local check (INT8 model, Windows laptop): end-to-end `/predict` p50 17 ms, p95 21 ms over 30 calls.

> The example above is a synthetic green ellipse, not a leaf. Without the OOD check the
> classifier said "Soybean healthy" with 87% confidence and status `confident`. With the
> deployed Mahalanobis head its `ood_score` (-3408) is far below the threshold (-1027, set to
> keep 95% of PlantVillage val images), so the API answers `uncertain`.
> The model file and `ood_threshold.json` ship together; the API reads the threshold from it.

### Monitoring

- Every prediction is logged as one JSON line (stdout, plus `PREDICTION_LOG=path.jsonl` if set):
  time, request id, label, confidence, `ood_score`, status, latency, image size. **No images and
  no filenames are stored.**
- `GET /metrics` exposes Prometheus metrics, including `pds_uncertain_rate` over the last 100 /
  1000 requests and the last 15 minutes. `GET /monitoring/summary` gives the same as JSON with a
  per-minute timeline.
- A rising uncertain rate means incoming photos look less like the training data (drift), and it
  needs no labels. `python -m scripts.drift_report logs/predictions.jsonl --bucket-minutes 60`
  flags buckets whose rate is significantly above the 5% baseline.

In a simulated drift (0% -> 60% field photos) the report raised its first alert as soon as 30%
of traffic was field photos, while **mean confidence stayed at 1.000 the whole time**: confidence
alone would not have shown the drift. Details: [reports/week9](reports/week9/results.md).

### Docker

```bash
# model at ./artifacts/model.int8.onnx, then:
docker compose up --build
bash scripts/smoke_test.sh http://localhost:8000
```

Or pull the image CI publishes and mount a model:

```bash
docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" ghcr.io/hohiphop1234/plant-disease-service:latest
```

Serving image: **106 MB** (multi-stage, `python:3.11-slim`, ONNX Runtime only) vs **7,022 MB**
for a naive single-stage image with PyTorch, see [reports/week5](reports/week5/results.md).

### Training and evaluation

```bash
pip install -e ".[train,dev]"
python -m scripts.prepare_data --pv-src <PlantVillage color dir> --pd-src <PlantDoc test dir>
python -m src.training.train --config configs/train.yaml      # logs to MLflow (sqlite)
python -m scripts.export_onnx && python -m scripts.quantize_onnx
python -m scripts.compare_runtimes                           # PyTorch vs ONNX vs INT8
```

On Kaggle: `scripts/kaggle_run.sh` (GPU, training) and `scripts/kaggle_week3.sh` (CPU, export + benchmark).

Expected data layout (ImageFolder): `data/plantvillage/{train,val,test}/<class>/*.jpg` and
`data/plantdoc/<class>/*.jpg`, PlantDoc class names mapped by `configs/plantdoc_to_plantvillage.yaml`.

### CI/CD

Every push and pull request runs [`ci.yml`](.github/workflows/ci.yml):
`ruff check` -> `pytest` -> `docker compose up` with a dummy model -> smoke test.
Pushes to `main` also publish `ghcr.io/hohiphop1234/plant-disease-service:latest` and `:<sha>`.
[`docker-size.yml`](.github/workflows/docker-size.yml) re-measures image sizes when Docker files change.

### Tests / lint

```bash
pytest
ruff check .
```

## 6. Limitations and next steps
_TBD._
