#!/usr/bin/env bash
# One command: install, run the tests, measure the approval gate, then open the app at http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-cached-only}"   # cached rules run offline; a real key compiles new ones
pip install -q -e ".[dev]"
python -m pytest -q                       # downloads the public dataset on first run
python -m hindsight.gate > /dev/null && echo "wrote reports/gate_real.json"
[ "${1:-}" = "--no-serve" ] || python -m uvicorn hindsight.app:app --port 8000
