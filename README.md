# fault-tolerant-training

Sync FSDP2 training of a tiny GPT, with DCP sharded checkpoints. MVP baseline:
on any worker failure the whole job dies and resumes from the last checkpoint.

## Layout

```
ftt/            model, data, training loop, checkpoint helpers
scripts/        launch / sync / kill helpers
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

## Knobs

`ftt/train.py` flags: `--steps`, `--batch`, `--lr`, `--ckpt-dir`, `--ckpt-every`,
`--keep`, `--log-every`, `--seed`. Model size lives in `ftt/model.py:GPTConfig`.
