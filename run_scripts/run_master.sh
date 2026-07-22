#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_PATH="${OUTPUT_PATH:-results/reproduced-master.jsonl}"
METRICS_PATH="${METRICS_PATH:-results/reproduced-master-metrics.json}"
RESUME_FLAG=()
if [[ "${RESUME:-0}" == "1" ]]; then
  RESUME_FLAG=(--resume)
elif [[ -e "$OUTPUT_PATH" ]]; then
  echo "Refusing to overwrite $OUTPUT_PATH; set RESUME=1 or choose OUTPUT_PATH." >&2
  exit 2
fi

"$PYTHON_BIN" src/eval/infer_xlrs_lite.py \
  --model-path checkpoints/ZoomEarth-3B \
  --data-path data/XLRS-Bench-lite \
  --output "$OUTPUT_PATH" \
  --metrics-output "$METRICS_PATH" \
  --seed 20260721 \
  "${RESUME_FLAG[@]}"
