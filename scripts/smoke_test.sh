#!/usr/bin/env bash
# Smoke-test a running API: health, model-info, a valid image and the error cases.
# Usage: bash scripts/smoke_test.sh [base_url]
set -euo pipefail
URL="${1:-http://localhost:8000}"
TMP=$(mktemp -d)

for i in $(seq 1 30); do
  curl -fs "$URL/health" >/dev/null && break
  sleep 2
done
curl -fs "$URL/health"; echo
curl -fs "$URL/model-info"; echo

python - "$TMP" <<'EOF'
import sys
from PIL import Image
d = sys.argv[1]
Image.new("RGB", (320, 240), (40, 140, 60)).save(f"{d}/leaf.jpg")
Image.new("RGB", (8, 8)).save(f"{d}/tiny.bmp")
open(f"{d}/note.txt", "w").write("not an image")
EOF

expect() {  # expect <http_code> <file>
  code=$(curl -s -o "$TMP/out.json" -w "%{http_code}" -F "file=@$2" "$URL/predict")
  echo "POST /predict $(basename "$2") -> $code $(head -c 200 "$TMP/out.json")"
  [ "$code" = "$1" ] || { echo "expected $1"; exit 1; }
}
expect 200 "$TMP/leaf.jpg"
expect 415 "$TMP/tiny.bmp"
expect 400 "$TMP/note.txt"
echo "smoke test passed"
