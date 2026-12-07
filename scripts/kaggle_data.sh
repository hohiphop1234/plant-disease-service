#!/usr/bin/env bash
# Fetch PlantVillage + PlantDoc and build data/ (shared by the Kaggle run scripts).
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

python scripts/prepare_data.py --pv-src "$PV_SRC" --pd-src /tmp/plantdoc/test \
  --pd-train-src /tmp/plantdoc/train --out data
