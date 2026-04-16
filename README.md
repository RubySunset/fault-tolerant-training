# Fault-tolerant LLM training

Synchronous FSDP2 training of a tiny GPT with DCP sharded checkpoints. Two modes:

- Baseline (`ftt/train.py`, torchrun): worker death -> job dies -> relaunch resumes from disk.
- FT (Fault-Tolerant) mode (`ftt/train_ft.py` + `ftt/lighthouse.py`): external lighthouse owns membership; workers heartbeat and rebuild FSDP + reload DCP on quorum changes; per-process supervisor respawns on non-zero exit.

## Codebase structure

```
ftt/
  model.py        tiny GPT (3.25M params)
  data.py         random-token loader (model quality is irrelevant for this project)
  checkpoint.py   DCP sharded save/load
  train.py        baseline trainer (torchrun)
  lighthouse.py   FT mode: HTTP membership + quorum server
  manager.py      FT mode: trainer-side heartbeat client
  train_ft.py     FT mode: rebuild-on-quorum-change trainer
scripts/          misc helper scripts: launch / sync / kill
```

## Install

Before running anything, enter Python environment and install dependencies:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Baseline — single node

```
NPROC=2 ./scripts/launch_local.sh --steps 200 --ckpt-every 50 --log-every 20
```

Resume is automatic - if you rerun the same command, it will detect `checkpoints/LATEST`.

## Baseline — multi-node (komodo01 + komodo03)

```
./scripts/sync_to_komodo03.sh

# komodo01
NODE_RANK=0 NPROC=2 NNODES=2 ./scripts/launch_multi.sh --steps 100

# komodo03
ssh komodo03 'cd fault-tolerant-training && \
    NODE_RANK=1 NPROC=2 NNODES=2 MASTER_ADDR=192.168.10.219 \
    ./scripts/launch_multi.sh --steps 100'
```

## Baseline failure demo

```
rm -rf checkpoints
NPROC=2 ./scripts/launch_local.sh --steps 1000 --ckpt-every 10 --log-every 10 &
./scripts/kill_worker.sh 5 1
```

Job dies with `ChildFailedError`; rerun the launch to resume from the last checkpoint.

## FT mode

```
# lighthouse on komodo01
MIN_REPLICAS=2 ./scripts/start_lighthouse.sh

# workers (any node; supervisor respawns on death)
NPROC=3 LIGHTHOUSE=http://127.0.0.1:8765 ./scripts/launch_ft.sh \
    --steps 600 --ckpt-every 10 --log-every 10
```

Workers heartbeat every 1s, eviction occours if there's no response after 5s. Logs at `/tmp/ftt_<host>_w<i>.log`.

The trainer registers an `on_quorum_change` callback so the heartbeat thread aborts the active NCCL PG (`_abort_process_group`) when a new version is published; the main thread catches the resulting exception, tears down model/optim, rebuilds at the new world, and reloads DCP.

## FT failure demo

```
ssh komodo03 /tmp/ftt_test_v3.sh
```

Verified: 3 workers train at world=3 -> kill rank 2 -> eviction at +5 s -> survivors rebuild at world=2 in ≈ 7 s -> resume from last DCP checkpoint.

## Known issues

- The killed worker's supervisor will re-`/join` with the same `worker_id` and refresh `last_hb`, blocking eviction. Workaround: `MAX_RESTARTS=0`. Fix: include PID in `worker_id`.
- The rebuilt PG also hangs after a few steps — leftover NCCL state in-process bleeds across init/destroy cycles. Fix: use `dist.new_group()` per version instead of recreating the default group.

## Knobs

Trainers share `--steps --batch --lr --ckpt-dir --ckpt-every --keep --log-every --seed`. `train_ft.py` adds `--lighthouse --local-rank --nccl-timeout-s`. Model in `ftt/model.py:GPTConfig`.
