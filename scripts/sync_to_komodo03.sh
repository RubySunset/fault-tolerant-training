#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

DEST="${DEST:-komodo03:fault-tolerant-training/}"
exec rsync -az --delete \
    --exclude='.venv' \
    --exclude='__pycache__' \
    --exclude='checkpoints' \
    --exclude='runs' \
    --exclude='.git' \
    ./ "$DEST"
