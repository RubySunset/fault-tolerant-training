#!/usr/bin/env bash
# Kills one local torchrun worker after DELAY seconds. Usage: ./kill_worker.sh [DELAY] [LOCAL_RANK]
set -euo pipefail

DELAY="${1:-10}"
TARGET_LOCAL_RANK="${2:-1}"

sleep "$DELAY"

PID="$(pgrep -f "ftt.train" | while read p; do
    if grep -aoE 'LOCAL_RANK=[0-9]+' "/proc/$p/environ" 2>/dev/null \
       | head -1 | grep -q "LOCAL_RANK=${TARGET_LOCAL_RANK}\b"; then
        echo "$p"; break
    fi
done)"

if [ -z "$PID" ]; then
    echo "no worker with LOCAL_RANK=$TARGET_LOCAL_RANK found" >&2
    exit 1
fi

echo "killing pid=$PID (LOCAL_RANK=$TARGET_LOCAL_RANK)"
kill -9 "$PID"
