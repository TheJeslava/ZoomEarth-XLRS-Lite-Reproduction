#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

sha256sum --check artifacts/results-sha256.txt
PYTHONPATH=src/eval "${PYTHON_BIN:-python}" -m unittest discover \
  -s src/eval -p 'test_*.py' -v
echo "Published results are byte-identical and independently rescore correctly."
