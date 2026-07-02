#!/usr/bin/env bash
# Start the resident-model backend on :8000.
# Loads the `steering/` package from the repo root; reuses the project venv.
set -euo pipefail

cd "$(dirname "$0")"                 # ui/backend
ROOT="$(cd ../.. && pwd)"            # repo root (has steering/ and .venv/)

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PYTORCH_ENABLE_MPS_FALLBACK=1  # route Metal-unimplemented ops to CPU on MPS

exec "$ROOT/.venv/bin/uvicorn" server:app --reload --port 8000
