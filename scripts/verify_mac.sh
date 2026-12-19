#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
mkdir -p reports/mac
export REPORT_DIR=reports/mac
export PYTHONUNBUFFERED=1
"$PYTHON" -m pytest tests -q | tee reports/mac/pytest.log
"$PYTHON" -m tests.smoke_live baseline | tee reports/mac/baseline_smoke.log
"$PYTHON" -m tests.smoke_live phobert | tee reports/mac/phobert_smoke.log
"$PYTHON" -m src.report_html --input data/processed/test.csv --output reports/mac/dashboard.html --predictor phobert
echo "Kiểm thử Mac hoàn tất. Xem reports/mac/."
