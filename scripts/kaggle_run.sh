#!/usr/bin/env bash
# Week 2: train + evaluate inside a Kaggle notebook (GPU + Internet on).
# In a notebook cell:
#   !git clone https://github.com/hohiphop1234/plant-disease-service && cd plant-disease-service && bash scripts/kaggle_run.sh
# Outputs land in /kaggle/working/outputs (model.pt, labels.json, results.md/json, mlflow.zip).
set -euo pipefail

bash scripts/kaggle_data.sh
pip install -q "mlflow>=2.11"
python -m src.training.train --config "${CONFIG:-configs/train_kaggle.yaml}"

OUT=/kaggle/working/outputs
mkdir -p "$OUT"
cp artifacts/model.pt artifacts/labels.json artifacts/results.md artifacts/results.json "$OUT"/
zip -qr "$OUT/mlflow.zip" mlflow.db mlruns
cat "$OUT/results.md"
