import os
import shutil

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)


# Each save lands in a fresh dir; LATEST is rewritten atomically so resume
# doesn't race a half-written checkpoint.
def save(ckpt_root: str, step: int, model, optimizer) -> None:
    rank = dist.get_rank()
    target = os.path.join(ckpt_root, f"step_{step:08d}")
    if rank == 0:
        os.makedirs(target, exist_ok=True)
    dist.barrier()

    msd, osd = get_state_dict(model, optimizer)
    state = {"model": msd, "optim": osd, "step": step}
    dcp.save(state, checkpoint_id=target)

    if rank == 0:
        latest = os.path.join(ckpt_root, "LATEST")
        tmp = latest + ".tmp"
        if os.path.islink(tmp) or os.path.exists(tmp):
            os.remove(tmp)
        os.symlink(os.path.basename(target), tmp)
        os.replace(tmp, latest)
    dist.barrier()


def load_if_exists(ckpt_root: str, model, optimizer) -> int:
    latest = os.path.join(ckpt_root, "LATEST")
    if not os.path.islink(latest):
        return 0
    target = os.path.join(ckpt_root, os.readlink(latest))
    if not os.path.isdir(target):
        return 0

    msd, osd = get_state_dict(model, optimizer)
    state = {"model": msd, "optim": osd, "step": 0}
    dcp.load(state, checkpoint_id=target)
    set_state_dict(
        model, optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optim"],
        options=StateDictOptions(strict=True),
    )
    return int(state["step"])


def prune(ckpt_root: str, keep: int) -> None:
    if dist.get_rank() != 0:
        return
    if not os.path.isdir(ckpt_root):
        return
    steps = sorted(
        d for d in os.listdir(ckpt_root)
        if d.startswith("step_") and os.path.isdir(os.path.join(ckpt_root, d))
    )
    for d in steps[:-keep]:
        shutil.rmtree(os.path.join(ckpt_root, d), ignore_errors=True)
