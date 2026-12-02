#!/usr/bin/env bash
# Week 3: export ONNX, quantize to INT8, compare PyTorch vs ONNX vs ONNX-INT8 on CPU.
# Run in a Kaggle notebook with Internet on and NO accelerator (we want CPU numbers),
# with the week-2 training notebook's output attached as input (it holds model.pt).
#   !git clone https://github.com/hohiphop1234/plant-disease-service && cd plant-disease-service && bash scripts/kaggle_week3.sh
set -euo pipefail

MODEL_PT="${MODEL_PT:-$(find /kaggle/input -name model.pt 2>/dev/null | head -n1 || true)}"
if [ -z "$MODEL_PT" ]; then
  echo "model.pt not found: attach the training notebook's output as input" >&2
  exit 1
fi
echo "Using weights: $MODEL_PT"

bash scripts/kaggle_data.sh
pip install -q onnx onnxruntime onnxscript

mkdir -p artifacts
python scripts/export_onnx.py --weights "$MODEL_PT" --out artifacts/model.onnx
python scripts/quantize_onnx.py --model artifacts/model.onnx --out artifacts/model.int8.onnx
python scripts/compare_runtimes.py --weights "$MODEL_PT" \
  --onnx artifacts/model.onnx --onnx-int8 artifacts/model.int8.onnx --out reports/week3

OUT=/kaggle/working/outputs
mkdir -p "$OUT"
cp artifacts/model.onnx artifacts/model.int8.onnx reports/week3/results.md reports/week3/results.json "$OUT"/
cat reports/week3/results.md
