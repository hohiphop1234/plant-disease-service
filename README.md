# Plant Disease Service

![CI](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/ci.yml/badge.svg)

Plant disease classifier served via FastAPI + ONNX Runtime, with out-of-distribution
(OOD) detection so the service answers "uncertain" on field images unlike PlantVillage.

> Status: week 3 of the 12-week plan (training, PV vs PD evaluation, ONNX export + INT8 done). Sections below are filled in as the plan progresses.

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

- _TBD: OOD methods (AUROC, FPR@95TPR) (week 8)._

## 4. Demo
_TBD (week 10)._

## 5. Run

```bash
pip install -e ".[train,dev]"

# train + evaluate on PlantVillage test and PlantDoc (logs to MLflow)
python -m src.training.train --config configs/train.yaml

# export + verify ONNX, benchmark
python -m scripts.export_onnx
python -m scripts.benchmark

# serve
uvicorn src.serving.main:app --reload
curl -F "file=@leaf.jpg" http://localhost:8000/predict

# tests / lint
pytest
ruff check .
```

Expected data layout (ImageFolder): `data/plantvillage/{train,val,test}/<class>/*.jpg` and `data/plantdoc/<class>/*.jpg`
with matching class names.

## 6. Limitations and next steps
_TBD._
