#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

"${PYTHON_BIN:-python}" src/eval/infer_xlrs_lite.py \
  --score-only \
  --output results/zoomearth-xlrs-lite-final.jsonl \
  --metrics-output results/zoomearth-xlrs-lite-final-metrics.json
