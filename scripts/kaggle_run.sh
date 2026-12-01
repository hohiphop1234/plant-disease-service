#!/usr/bin/env bash
# Run the full week-2 pipeline inside a Kaggle notebook (GPU + Internet on).
# In a notebook cell:
#   !git clone https://github.com/hohiphop1234/plant-disease-service && cd plant-disease-service && bash scripts/kaggle_run.sh
# Outputs land in /kaggle/working/outputs (model.pt, labels.json, results.md/json, mlruns.zip).
set -euo pipefail

PV_SRC="${PV_SRC:-}"
if [ -z "$PV_SRC" ]; then
  # Kaggle dataset "abdallahalidev/plantvillage-dataset" if attached, else sparse-clone from GitHub
  PV_SRC=$(find /kaggle/input -maxdepth 4 -type d -name color 2>/dev/null | head -n1 || true)
fi
if [ -z "$PV_SRC" ]; then
  [ -d /tmp/pv ] || git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset /tmp/pv
  git -C /tmp/pv sparse-checkout set raw/color
  PV_SRC=/tmp/pv/raw/color
fi
echo "PlantVillage source: $PV_SRC"

[ -d /tmp/plantdoc ] || git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset /tmp/plantdoc

pip install -q "mlflow>=2.11"
python scripts/prepare_data.py --pv-src "$PV_SRC" --pd-src /tmp/plantdoc/test --out data
python -m src.training.train --config "${CONFIG:-configs/train_kaggle.yaml}"

OUT=/kaggle/working/outputs
mkdir -p "$OUT"
cp artifacts/model.pt artifacts/labels.json artifacts/results.md artifacts/results.json "$OUT"/
zip -qr "$OUT/mlflow.zip" mlflow.db mlruns
cat "$OUT/results.md"
