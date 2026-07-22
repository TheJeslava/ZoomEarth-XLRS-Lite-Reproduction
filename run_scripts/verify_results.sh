#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

sha256sum --check artifacts/results-sha256.txt
sha256sum --check artifacts/diagnostic-sha256.txt
PYTHONPATH=src/eval "${PYTHON_BIN:-python}" -m unittest discover \
  -s src/eval -p 'test_*.py' -v
"${PYTHON_BIN:-python}" src/eval/infer_xlrs_lite.py \
  --score-only \
  --output results/zoomearth-xlrs-lite-final.jsonl \
  --metrics-output results/zoomearth-xlrs-lite-final-metrics.json
"${PYTHON_BIN:-python}" src/eval/audit_final_results.py
echo "Published results are byte-identical and independently rescore correctly."
