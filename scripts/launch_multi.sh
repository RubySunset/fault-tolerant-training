#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

NODE_RANK="${NODE_RANK:?set NODE_RANK=0 on komodo01, 1 on komodo03}"
NPROC="${NPROC:-4}"
MASTER_ADDR="${MASTER_ADDR:-192.168.10.219}"
MASTER_PORT="${MASTER_PORT:-29500}"
NNODES="${NNODES:-2}"

# Pin NCCL to the local subnet so it doesn't try the public/Tailscale IPs.
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp3s0f1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-enp3s0f1}"

exec .venv/bin/torchrun \
    --nnodes="$NNODES" \
    --node-rank="$NODE_RANK" \
    --nproc-per-node="$NPROC" \
    --master-addr="$MASTER_ADDR" \
    --master-port="$MASTER_PORT" \
    -m ftt.train "$@"
