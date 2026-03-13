import argparse
import os
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

from ftt.checkpoint import load_if_exists, prune, save
from ftt.data import RandomTokenLoader
from ftt.model import GPTConfig, TinyGPT


def setup_dist() -> tuple[int, int, int]:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
    return rank, local_rank, world


def shard_model(model: TinyGPT) -> TinyGPT:
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.blocks:
        fully_shard(block, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    return model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--ckpt-every", type=int, default=50)
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rank, local_rank, world = setup_dist()
    device = torch.device(f"cuda:{local_rank}")

    cfg = GPTConfig()
    torch.manual_seed(args.seed)
    model = TinyGPT(cfg).to(device)
    if rank == 0:
        print(f"[rank0] params={model.num_params()/1e6:.2f}M world={world}", flush=True)

    model = shard_model(model)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    loader = RandomTokenLoader(cfg.vocab_size, cfg.ctx_len, args.batch, args.seed + rank, device)

    start_step = load_if_exists(args.ckpt_dir, model, optim)
    if rank == 0 and start_step > 0:
        print(f"[rank0] resumed from step {start_step}", flush=True)

    model.train()
    t0 = time.time()
    last_log = t0
    for step in range(start_step, args.steps):
        x, y = loader.next_batch()
        _, loss = model(x, y)
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)

        if rank == 0 and (step + 1) % args.log_every == 0:
            now = time.time()
            dt = (now - last_log) / args.log_every
            last_log = now
            print(f"[rank0] step {step+1:6d}  loss {loss.item():.4f}  {dt*1000:.1f} ms/step", flush=True)

        if (step + 1) % args.ckpt_every == 0:
            save(args.ckpt_dir, step + 1, model, optim)
            prune(args.ckpt_dir, args.keep)
            if rank == 0:
                print(f"[rank0] saved ckpt @ step {step+1}", flush=True)

    if rank == 0:
        print(f"[rank0] done in {time.time()-t0:.1f}s", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
