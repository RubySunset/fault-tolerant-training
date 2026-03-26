#!/usr/bin/env bash
# Spawn NPROC workers on this node. Each worker runs in a supervisor loop
# that respawns it on non-zero exit (NCCL watchdog SIGABRT, etc).
# Bypasses torchrun: torchrun's elastic agent dies on any worker death,
# which is exactly the failure mode we are trying to survive.
set -uo pipefail
cd "$(dirname "$0")/.."

NPROC="${NPROC:-2}"
LIGHTHOUSE="${LIGHTHOUSE:?set LIGHTHOUSE=http://192.168.10.219:8765}"
LOG_DIR="${LOG_DIR:-/tmp}"
MAX_RESTARTS="${MAX_RESTARTS:-20}"

# BLOCKING_WAIT=1 makes collective wait() synchronous so a watchdog timeout
# raises a Python exception we can catch (otherwise the kernel may spin on
# the GPU after a peer dies).
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp3s0f1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-enp3s0f1}"

HOST=$(hostname -s)
EXTRA=("$@")

worker_loop() {
    local i=$1
    local logf="${LOG_DIR}/ftt_${HOST}_w${i}.log"
    : > "$logf"
    local restarts=0
    while [ "$restarts" -le "$MAX_RESTARTS" ]; do
        .venv/bin/python -u -m ftt.train_ft \
            --lighthouse "$LIGHTHOUSE" \
            --local-rank "$i" \
            "${EXTRA[@]}" >> "$logf" 2>&1
        rc=$?
        if [ "$rc" -eq 0 ]; then
            echo "[supervisor w$i] clean exit" >> "$logf"
            return 0
        fi
        restarts=$((restarts + 1))
        echo "[supervisor w$i] rc=$rc restart $restarts/$MAX_RESTARTS" >> "$logf"
        sleep 1
    done
    echo "[supervisor w$i] giving up after $MAX_RESTARTS restarts" >> "$logf"
    return 1
}

pids=()
for i in $(seq 0 $((NPROC - 1))); do
    worker_loop "$i" &
    pids+=("$!")
done

cleanup() {
    for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null || true; done
    pkill -f "ftt.train_ft.*--local-rank" 2>/dev/null || true
    wait 2>/dev/null || true
    echo "cleanup done"
}
trap cleanup INT TERM

wait "${pids[@]}"
echo "all workers exited"
