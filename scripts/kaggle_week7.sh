#!/usr/bin/env bash
# Week 7: OOD scores (MSP, max-logit, energy, Mahalanobis) for PlantVillage vs PlantDoc.
# Kaggle notebook: GPU + Internet on, week-2 training notebook output attached as input.
#   !git clone https://github.com/hohiphop1234/plant-disease-service && cd plant-disease-service && bash scripts/kaggle_week7.sh
set -euo pipefail

MODEL_PT="${MODEL_PT:-$(find /kaggle/input -name model.pt 2>/dev/null | head -n1 || true)}"
if [ -z "$MODEL_PT" ]; then
  echo "model.pt not found: attach the training notebook's output as input" >&2
  exit 1
fi
echo "Using weights: $MODEL_PT"

bash scripts/kaggle_data.sh
# OOD = every PlantDoc image (train + test splits); the model never trained on PlantDoc.
python -m scripts.ood_eval --weights "$MODEL_PT" \
  --ood-dirs /tmp/plantdoc/train /tmp/plantdoc/test --out reports/week7 --save-dir artifacts/ood

OUT=/kaggle/working/outputs
mkdir -p "$OUT"
cp reports/week7/results.md reports/week7/results.json artifacts/ood/*.npz "$OUT"/
cat reports/week7/results.md
