#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

sha256sum --check artifacts/model-sha256.txt
sha256sum --check artifacts/xlrs-lite-sha256.txt
echo "Model and XLRS-Bench-lite asset hashes are valid."
