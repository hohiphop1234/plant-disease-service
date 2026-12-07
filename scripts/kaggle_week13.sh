#!/usr/bin/env bash
# Week 13: train with field photos (two runs) and rebuild the deployed OOD model.
# Kaggle notebook: GPU + Internet on. Optional input: the week-8 notebook output
# (model_ood.int8.onnx + ood_threshold.json) for a same-images comparison.
#   !git clone https://github.com/hohiphop1234/plant-disease-service && cd plant-disease-service && bash scripts/kaggle_week13.sh
set -euo pipefail

bash scripts/kaggle_data.sh
pip install -q "mlflow>=2.11" onnx onnxruntime

python -m src.training.train --config configs/train_field_aug.yaml
python -m src.training.train --config configs/train_field.yaml

BASE_ONNX=$(find /kaggle/input -name model_ood.int8.onnx 2>/dev/null | head -n1 || true)
BASE_ARGS=()
if [ -n "$BASE_ONNX" ]; then
  BASE_ARGS=(--baseline-dir "$(dirname "$BASE_ONNX")")
  echo "Week-8 model for comparison: $BASE_ONNX"
fi
python -m scripts.field_week13 --weights artifacts/pv_plus_field/model.pt \
  --runs artifacts/aug_only artifacts/pv_plus_field "${BASE_ARGS[@]}" \
  --artifacts artifacts/deploy --out reports/week13

OUT=/kaggle/working/outputs
mkdir -p "$OUT/aug_only" "$OUT/pv_plus_field"
for r in aug_only pv_plus_field; do
  cp artifacts/$r/model.pt artifacts/$r/results.md artifacts/$r/results.json \
     artifacts/$r/history.json "$OUT/$r"/
done
cp artifacts/deploy/model_ood.int8.onnx artifacts/deploy/ood_threshold.json \
   reports/week13/results.md reports/week13/results.json "$OUT"/
zip -qr "$OUT/mlflow.zip" mlflow.db mlruns 2>/dev/null || zip -qr "$OUT/mlflow.zip" mlflow.db
cat reports/week13/results.md
