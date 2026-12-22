#!/usr/bin/env bash
# Start the FinTrust API and the Streamlit analyst console together.
# Requires .env (or exported vars) with FINTRUST_TOKENS and the model
# settings; the UI reads FINTRUST_UI_API_URL / FINTRUST_UI_ANALYST_TOKEN.
set -euo pipefail
cd "$(dirname "$0")/.."

API_PORT="${API_PORT:-8000}"
UI_PORT="${UI_PORT:-8501}"

.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT

export FINTRUST_UI_API_URL="${FINTRUST_UI_API_URL:-http://127.0.0.1:$API_PORT}"
# Default to the seeded demo analyst token when none is configured.
export FINTRUST_UI_ANALYST_TOKEN="${FINTRUST_UI_ANALYST_TOKEN:-analyst-token-001}"
# Customer pages need a customer token; default to the seeded demo one.
export FINTRUST_UI_CUSTOMER_TOKEN="${FINTRUST_UI_CUSTOMER_TOKEN:-cust-token-1024}"

exec .venv/bin/python -m streamlit run ui/app.py \
    --server.port "$UI_PORT" --server.headless true
