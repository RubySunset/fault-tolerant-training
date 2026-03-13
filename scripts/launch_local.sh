#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

NPROC="${NPROC:-2}"

exec .venv/bin/torchrun \
    --standalone \
    --nnodes=1 \
    --nproc-per-node="$NPROC" \
    -m ftt.train "$@"
