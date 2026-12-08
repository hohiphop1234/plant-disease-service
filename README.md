# Plant Disease Service

[![CI](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/ci.yml/badge.svg)](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/ci.yml)
[![Docker image size](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/docker-size.yml/badge.svg)](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/docker-size.yml)
[![Demo on Hugging Face](https://img.shields.io/badge/demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/hovip1285/plant-disease-service)

A plant-disease classifier served as an API that **knows when it doesn't know**: photos that do
not look like its training data get `status: "uncertain"` instead of a confident wrong answer.
PyTorch -> ONNX (INT8) · FastAPI · Docker · GitHub Actions · MLflow · Gradio · Hugging Face Spaces.

**Live demo:** https://huggingface.co/spaces/hovip1285/plant-disease-service

![Demo: a PlantVillage photo gets a label, a field photo of the same disease gets "uncertain"](docs/demo.gif)

<sub>Demo images: one photo from the PlantVillage dataset and one from PlantDoc, used under their respective dataset licenses.</sub>

Write-up (Vietnamese): [docs/blog_vi.md](docs/blog_vi.md) · demo video script: [docs/demo_video_script.md](docs/demo_video_script.md)

## 1. Problem

A ResNet18 trained on PlantVillage (lab photos of one leaf on a plain background) is almost
perfect on PlantVillage, and almost useless on real field photos of the **same 38 classes**:

| Dataset | Images | Accuracy | Macro-F1 |
|---|---|---|---|
| PlantVillage test (lab) | 5,459 | **99.87%** | 0.998 |
| PlantDoc test (field) | 236 | **19.49%** | 0.141 |

Worse, it stays confident: a synthetic green ellipse was labelled "Soybean healthy" at 87%,
and during a simulated shift to field photos the mean confidence stayed at 1.000.
So the service has to detect *when* its input is unlike PlantVillage and say so.

## 2. Architecture

```mermaid
flowchart TB
  subgraph Training["Training (Kaggle GPU)"]
    PV[PlantVillage<br/>train/val/test] --> T[ResNet18<br/>train + MLflow]
    T --> E[Eval: PV test vs PlantDoc]
    T --> M[Mahalanobis stats<br/>on PV train features]
    T & M --> X[ONNX export: logits + ood_score<br/>INT8 convs]
    PVval[PV val] --> TH[threshold at 95% TPR<br/>ood_threshold.json]
    X --> TH
  end
  subgraph Serving["Serving (ONNX Runtime, no PyTorch)"]
    API[FastAPI /predict] --> ORT[model_ood.int8.onnx]
    ORT --> D{ood_score >= threshold?}
    D -- yes --> C[confident + label]
    D -- no --> U[uncertain]
    API --> LOG[JSON logs<br/>/metrics: uncertain rate]
    UI[Gradio UI] --> API
  end
  X --> ORT
  TH --> D
  GH[GitHub Actions:<br/>ruff, pytest, docker compose smoke test, GHCR] -.-> API
  HF[Hugging Face Space] -.-> UI
```

- One ONNX file returns both the class logits and a Mahalanobis OOD score computed from the
  network's own penultimate features, so model and detector can't drift apart. The threshold
  ships next to it in `ood_threshold.json`.
- The UI and the REST API call the same prediction function; both are logged and counted.
- A rising share of `uncertain` answers is the drift signal (no labels needed).

## 3. Results

**Domain shift** (week 2): see the table above, [reports/week2](reports/week2/results.md).

**Inference on CPU** (batch 1, 4 threads, [reports/week3](reports/week3/results.md)):

| Runtime | Size | p50 | p95 | PV test acc | Agrees with PyTorch |
|---|---|---|---|---|---|
| PyTorch FP32 | 44.9 MB | 29.8 ms | 32.4 ms | 99.87% | 100% |
| ONNX FP32 | 44.8 MB | 19.6 ms | 21.0 ms | 99.87% | 100% |
| **ONNX INT8** | **11.3 MB** | **11.7 ms** | **13.3 ms** | 99.82% | 99.1% |

**OOD detection** (ID = PlantVillage test, OOD = all 2,578 PlantDoc photos, [reports/week7](reports/week7/results.md)):

| Method | AUROC | FPR@95%TPR |
|---|---|---|
| Max softmax probability | 0.9886 | 3.37% |
| Energy | 0.9887 | 3.76% |
| Mahalanobis (features) | 0.9963 | 0.97% |
| **Mahalanobis (L2-normalised features)** | **0.9988** | **0.43%** |

**Week-8 detector** (INT8 model, deployed until week 13, threshold chosen on PlantVillage *val* for 95% acceptance,
[reports/week8](reports/week8/results.md)):

| Held-out set | Answered `uncertain` |
|---|---|
| PlantVillage test (should pass) | 4.5% |
| PlantDoc field photos | 99.5% |
| Synthetic shapes / noise | 100% |
| CIFAR-10 (no plants) | 100% |

The few field photos that pass are right 64% of the time vs 13% for those flagged.

**Training with field photos** (week 13, [reports/week13](reports/week13/results.md)). Same
236 PlantDoc test photos; 11 byte-identical copies of them were removed from the training data:

| Model | PV test acc | PlantDoc test acc | PlantDoc macro-F1 |
|---|---|---|---|
| Baseline (PlantVillage only) | 99.87% | 19.5% | 0.141 |
| + field-style augmentation | 99.71% | 20.8% | 0.147 |
| **+ ~2,000 labelled PlantDoc field photos** | 99.03% | **64.8%** | **0.594** |

Augmentation alone does nothing; real field photos do. With the OOD head refitted on both
domains, the service answers 98% of field photos and is right on 63% of them, where the deployed
week-8 model said "uncertain" to 99%. The price: non-leaf rejection drops from 100% to 85-92% (a
threshold loose enough for varied field photos lets some junk through). Since 2026-12-08 the Space
runs this week-13 model (version `0.4.0-int8-ood-field`, sha256 `bda478a614d5ed35`).

**Serving** ([week 5](reports/week5/results.md), [week 9](reports/week9/results.md), [week 11](reports/week11/results.md)):

| | |
|---|---|
| Docker image | 106 MB (vs 7,022 MB naive image with PyTorch) |
| Laptop, 1 worker | ~190 req/s with p95 < 200 ms (2.1x after moving inference off the event loop) |
| Hugging Face Space (free) | 21.5 req/s at 8 users, p95 410 ms from the laptop, no errors |
| Drift simulation | alert raised once 30% of traffic was field photos; mean confidence stayed 1.000 |

## 4. Demo

**https://huggingface.co/spaces/hovip1285/plant-disease-service**: upload a leaf photo; field photos,
other plants and non-leaf images get "uncertain". The Space also serves the REST API under `/api`:

```bash
curl -F "file=@leaf.jpg" https://hovip1285-plant-disease-service.hf.space/api/predict
```

```json
{"label": "Soybean___healthy", "confidence": 0.856,
 "top3": [{"label": "Soybean___healthy", "confidence": 0.856}, "..."],
 "ood_score": -3407.6, "status": "uncertain"}
```

(That input was a synthetic green ellipse: without the OOD check the answer would have been
"Soybean healthy, 86%".) How the Space is built and its cloud latency: [reports/week10](reports/week10/results.md).

## 5. Run

### API (ONNX Runtime only)

```bash
pip install -r requirements-serving.txt
# artifacts/model_ood.int8.onnx + artifacts/ood_threshold.json (from scripts/ood_week8.py),
# or point MODEL_PATH / OOD_THRESHOLD_PATH elsewhere
uvicorn src.serving.main:app --port 8000          # UI too: python -m src.serving.space_app
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | multipart `file` (JPEG/PNG/WEBP, max 5 MB) -> label, confidence, top-3, `ood_score`, `status` |
| `GET /health`, `GET /model-info` | liveness; model version, sha256, classes, OOD method + threshold |
| `GET /metrics`, `GET /monitoring/summary` | Prometheus metrics; uncertain rate per window and per minute |
| `GET /docs` | OpenAPI docs |

Errors: 400 not an image, 413 too large, 415 unsupported format, 422 missing file.
Each prediction is logged as one JSON line (`PREDICTION_LOG=path.jsonl` to also write a file);
**no images and no filenames are stored**. `python -m scripts.drift_report <log> --bucket-minutes 60`
flags periods whose uncertain rate is significantly above the 5% baseline.

### Docker

```bash
docker compose up --build                 # mounts ./artifacts read-only
bash scripts/smoke_test.sh http://localhost:8000
# or the image CI publishes:
docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" ghcr.io/hohiphop1234/plant-disease-service:latest
```

### Training and evaluation

```bash
pip install -e ".[train,dev]"
python -m scripts.prepare_data --pv-src <PlantVillage color dir> --pd-src <PlantDoc test dir>
python -m src.training.train --config configs/train.yaml       # MLflow (sqlite)
python -m scripts.ood_week8 --pd-dirs <PlantDoc train> <PlantDoc test>   # OOD model + threshold
```

Kaggle one-liners (clone + run): `scripts/kaggle_run.sh` (training, GPU), `kaggle_week3.sh`
(ONNX/INT8 benchmark, CPU), `kaggle_week7.sh` (OOD comparison), `kaggle_week8.sh` (deployed OOD model),
`kaggle_week13.sh` (training with PlantDoc field photos + rebuilt OOD model).
Data layout: `data/plantvillage/{train,val,test}/<class>/`, PlantDoc names mapped by
`configs/plantdoc_to_plantvillage.yaml`.

### CI/CD, tests, load test

- [`ci.yml`](.github/workflows/ci.yml) on every push/PR: `ruff` -> `pytest` -> `docker compose up`
  with a dummy model -> smoke test; `main` publishes `ghcr.io/hohiphop1234/plant-disease-service`.
- `pytest` and `ruff check .` locally.
- `locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless --csv loadtest/out/run`
  then `python -m loadtest.summarize loadtest/out/run --p95-ms 200`.

## 6. Limitations and next steps

- **The model itself does not generalise to the field.** The OOD check makes the service honest,
  not accurate: almost every field photo is answered `uncertain`, including some it labels
  correctly. Week 13 shows the way out: adding ~2,000 labelled field photos lifts field accuracy
  from 19.5% to 64.8% (augmentation alone does not). 65% is still not good enough to act on;
  more field data, a per-domain threshold and a confidence floor are the next steps.
- **What the detector learns is partly "lab photo vs field photo".** It separates the datasets
  almost perfectly but that does not prove it can rank easy vs hard field photos; evaluate on
  a labelled field set where the classifier is often right.
- **Small and single-run numbers:** PlantDoc test has 236 images (about ±5 points), and each
  result comes from one training seed.
- **Monitoring state is in memory** and resets on restart; a real deployment would ship logs
  and metrics to a store (Prometheus/Grafana, a log bucket).
- **Free hosting:** the Space runs on shared ZeroGPU hardware (Docker / CPU tiers need PRO), can
  sleep after 48 h idle, and was load-tested only lightly (8 users).
