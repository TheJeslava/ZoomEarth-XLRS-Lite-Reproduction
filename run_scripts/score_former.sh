#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" src/eval/infer_xlrs_lite.py \
  --score-only \
  --output results/zoomearth-xlrs-lite.jsonl \
  --metrics-output results/zoomearth-xlrs-lite-metrics.json
