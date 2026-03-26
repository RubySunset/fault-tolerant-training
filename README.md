# fault-tolerant-training

Sync FSDP2 training of a tiny GPT with DCP sharded checkpoints. Two modes:

- **Baseline** (`ftt/train.py`, torchrun-launched). Any worker failure → whole
  job dies → relaunch resumes from last checkpoint.
- **FT mode** (`ftt/train_ft.py` + `ftt/lighthouse.py`). External lighthouse
  owns membership + quorum versioning; workers heartbeat and rebuild FSDP +
  reload DCP whenever the quorum changes. Each worker runs under a per-process
  supervisor that respawns on non-zero exit.

## Layout

```
ftt/
  model.py        tiny GPT (3.25M params)
  data.py         random-token loader
  checkpoint.py   DCP sharded save/load
  train.py        baseline trainer (torchrun)
  lighthouse.py   FT mode: standalone HTTP server (membership + quorum)
  manager.py      FT mode: trainer-side client (heartbeat + quorum cache)
  train_ft.py     FT mode: trainer that rebuilds on quorum change
scripts/          launch / sync / kill helpers
```

## Install (each node, /home is not shared between komodo01 and komodo03)

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run — single node

Default: 2 GPUs, FSDP2 across them.

```
NPROC=2 ./scripts/launch_local.sh --steps 200 --ckpt-every 50 --log-every 20
```

Resume is automatic: rerun the same command and it picks up `checkpoints/LATEST`.

## Run — multi-node (komodo01 + komodo03)

Sync code to komodo03 first (venv stays local on each box):

```
./scripts/sync_to_komodo03.sh
```

Launch — node 0 on komodo01, node 1 on komodo03:

```
# komodo01
NODE_RANK=0 NPROC=2 NNODES=2 ./scripts/launch_multi.sh --steps 100

# komodo03
ssh komodo03 'cd fault-tolerant-training && \
    NODE_RANK=1 NPROC=2 NNODES=2 MASTER_ADDR=192.168.10.219 \
    ./scripts/launch_multi.sh --steps 100'
```

Rendezvous is static on `192.168.10.219:29500`. NCCL is pinned to `enp3s0f1`
(set via `NCCL_SOCKET_IFNAME` in `launch_multi.sh`).

## Failure-injection demo

```
rm -rf checkpoints

# terminal A — train, save every 10 steps
NPROC=2 ./scripts/launch_local.sh --steps 1000 --ckpt-every 10 --log-every 10

# terminal B — kill local-rank 1 after 5s
./scripts/kill_worker.sh 5 1
```

Expected: terminal A dies with `ChildFailedError` / `exitcode: -9`. Rerunning
the same launch command picks up from the last saved step.

## FT mode (lighthouse-orchestrated)

```
# terminal A — lighthouse on komodo01
MIN_REPLICAS=2 ./scripts/start_lighthouse.sh

# terminal B — workers (no torchrun; per-worker supervisor respawns on death)
NPROC=3 LIGHTHOUSE=http://127.0.0.1:8765 ./scripts/launch_ft.sh \
    --steps 600 --ckpt-every 10 --log-every 10
```

Lighthouse responsibilities: heartbeat tracking (5s timeout), quorum versioning,
rank assignment within a quorum, master-addr/port allocation per version.
Workers re-fetch `mgr.current()` each step and rebuild PG + FSDP + reload DCP
when the version changes. Logs land in `/tmp/ftt_<host>_w<i>.log`.

### What FT mode currently demonstrates

- Lighthouse forms a quorum once `MIN_REPLICAS` workers have joined; rebumps
  the version every time membership changes.
- Workers gracefully tear down their FSDP + PG and reinit at the new world
  size when the quorum version changes (verified with a late joiner).
- A dead worker is evicted at `TIMEOUT_S` (default 5s), version bumps,
  surviving workers see the new world size.

### Known limitation

After a hard `kill -9`, NCCL collectives on the survivors do not raise
cleanly — the GPU kernel is uncancellable, and the dying process leaks a
CUDA context that prevents the supervisor's respawned worker from binding
the same GPU. This is the well-known PyTorch+NCCL gap that motivates
proactive `pg._abort()` from a side thread + warm spares — that's the next
milestone, not this one.

## Knobs

`ftt/train.py` and `ftt/train_ft.py` share: `--steps`, `--batch`, `--lr`,
`--ckpt-dir`, `--ckpt-every`, `--keep`, `--log-every`, `--seed`.
`train_ft.py` adds `--lighthouse`, `--local-rank`, `--nccl-timeout-s`.
Model size lives in `ftt/model.py:GPTConfig`.
