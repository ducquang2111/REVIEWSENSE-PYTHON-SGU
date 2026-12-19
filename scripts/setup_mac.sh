#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
command -v "$PYTHON_BIN" >/dev/null || { echo "Cần Python 3.12 (ví dụ brew install python@3.12)"; exit 1; }
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
command -v node >/dev/null || echo 'Thiếu Node.js; các ca JS có thể được bỏ qua. Cài Node.js trước nếu cần đủ 57 ca.'
bash scripts/verify_mac.sh
