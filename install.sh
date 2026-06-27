#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install --default-timeout=300 \
  pandas numpy scikit-learn pyyaml pyod pyarrow \
  fastapi "uvicorn[standard]" opensearch-py requests joblib pytest
pip install --default-timeout=300 torch --index-url https://download.pytorch.org/whl/cpu
echo "Done. Activate with: source .venv/bin/activate"
