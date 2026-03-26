#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MIN_REPLICAS="${MIN_REPLICAS:?set MIN_REPLICAS, e.g. 4 for 2 nodes x 2 GPUs}"
PORT="${PORT:-8765}"
TIMEOUT_S="${TIMEOUT_S:-5.0}"

exec .venv/bin/python -u -m ftt.lighthouse \
    --port "$PORT" \
    --min-replicas "$MIN_REPLICAS" \
    --timeout-s "$TIMEOUT_S" "$@"
