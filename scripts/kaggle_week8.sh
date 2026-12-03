#!/usr/bin/env bash
# Week 8: deployed OOD model (logits + Mahalanobis score), thresholds on PV val, evaluation.
# Kaggle notebook: GPU + Internet on, week-2 training notebook output attached as input.
#   !git clone https://github.com/hohiphop1234/plant-disease-service && cd plant-disease-service && bash scripts/kaggle_week8.sh
set -euo pipefail

MODEL_PT="${MODEL_PT:-$(find /kaggle/input -name model.pt 2>/dev/null | head -n1 || true)}"
if [ -z "$MODEL_PT" ]; then
  echo "model.pt not found: attach the training notebook's output as input" >&2
  exit 1
fi
echo "Using weights: $MODEL_PT"

bash scripts/kaggle_data.sh
pip install -q onnx onnxruntime
python -m scripts.ood_week8 --weights "$MODEL_PT" \
  --pd-dirs /tmp/plantdoc/train /tmp/plantdoc/test --artifacts artifacts --out reports/week8

OUT=/kaggle/working/outputs
mkdir -p "$OUT"
cp artifacts/model_ood.int8.onnx artifacts/model_ood.onnx artifacts/ood_threshold.json \
   reports/week8/results.md reports/week8/results.json "$OUT"/
cat reports/week8/results.md
