# Plant Disease Service

![CI](https://github.com/hohiphop1234/plant-disease-service/actions/workflows/ci.yml/badge.svg)

Plant disease classifier served via FastAPI + ONNX Runtime, with out-of-distribution
(OOD) detection so the service answers "uncertain" on field images unlike PlantVillage.

> Status: skeleton (week 1 of the 12-week plan). Sections below are filled in as the plan progresses.

## 1. Problem
A model with ~99% accuracy on PlantVillage drops sharply on PlantDoc (field images). _TBD: PV vs PD table._

## 2. Architecture
_TBD (week 11)._

## 3. Results
_TBD: PV vs PD, PyTorch vs ONNX vs INT8, OOD methods (AUROC, FPR@95TPR)._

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
