#!/usr/bin/env bash
# Kills the local FT worker with the given --local-rank after DELAY seconds.
# Usage: ./kill_ft_worker.sh [DELAY] [LOCAL_RANK]
set -euo pipefail

DELAY="${1:-5}"
TARGET="${2:-1}"

sleep "$DELAY"

PID="$(pgrep -af "ftt\.train_ft" | awk -v r="$TARGET" '
    {
        for (i=1; i<=NF; i++) {
            if ($i == "--local-rank" && $(i+1) == r) { print $1; exit }
        }
    }')"

if [ -z "$PID" ]; then
    echo "no FT worker with --local-rank=$TARGET found" >&2
    pgrep -af "ftt\.train_ft" >&2 || true
    exit 1
fi

echo "killing pid=$PID (--local-rank=$TARGET)"
kill -9 "$PID"
