import argparse
import os
import socket
import sys
import time
from datetime import timedelta
from urllib.parse import urlparse

import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

from ftt.checkpoint import load_if_exists, prune, save
from ftt.data import RandomTokenLoader
from ftt.manager import Manager, host_ip_to
from ftt.model import GPTConfig, TinyGPT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--lighthouse", required=True)
    p.add_argument("--local-rank", type=int, required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--ckpt-every", type=int, default=20)
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nccl-timeout-s", type=float, default=15.0)
    return p.parse_args()


def init_pg(a: dict, local_rank: int, timeout_s: float) -> None:
    os.environ["MASTER_ADDR"] = a["master_addr"]
    os.environ["MASTER_PORT"] = str(a["master_port"])
    os.environ["RANK"] = str(a["rank"])
    os.environ["WORLD_SIZE"] = str(a["world_size"])
    os.environ["LOCAL_RANK"] = str(local_rank)
    dist.init_process_group(
        backend="nccl",
        device_id=torch.device(f"cuda:{local_rank}"),
        timeout=timedelta(seconds=timeout_s),
    )


def build_model(cfg: GPTConfig, device: torch.device, seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    model = TinyGPT(cfg).to(device)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.blocks:
        fully_shard(block, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    return model


def abort_active_pg() -> None:
    if not dist.is_initialized():
        return
    try:
        pg = c10d._get_default_group()
        c10d._abort_process_group(pg)
    except Exception:
        pass


def main() -> int:
    args = parse_args()
    local_rank = args.local_rank
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    lh_host = urlparse(args.lighthouse).hostname or "127.0.0.1"
    my_ip = host_ip_to(lh_host)
    worker_id = f"{socket.gethostname()}:{local_rank}"

    mgr = Manager(args.lighthouse, worker_id, my_ip)
    # When the heartbeat thread sees a new quorum, abort the active NCCL
    # collective so the main thread can break out and rebuild.
    mgr.on_quorum_change(lambda _a: abort_active_pg())
    a = mgr.join(wait_s=120.0)
    mgr.start()
    print(f"[{worker_id}] joined v={a['version']} rank={a['rank']}/{a['world_size']} master={a['master_addr']}:{a['master_port']}", flush=True)

    cfg = GPTConfig()
    step = 0
    done = False

    while not done:
        # Take the latest assignment in case the hb thread updated it after join.
        latest = mgr.current()
        if latest and latest["version"] > a["version"]:
            a = latest

        model = optim = loader = None
        rebuild_reason = None
        try:
            init_pg(a, local_rank, args.nccl_timeout_s)
            model = build_model(cfg, device, args.seed)
            optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
            loaded = load_if_exists(args.ckpt_dir, model, optim)
            step = max(step, loaded)
            loader = RandomTokenLoader(cfg.vocab_size, cfg.ctx_len, args.batch, args.seed + a["rank"], device)

            if a["rank"] == 0:
                print(f"[v{a['version']} rank0] world={a['world_size']} resume_step={step}", flush=True)

            last_log = time.time()
            while step < args.steps:
                cur = mgr.current()
                if cur is not None and cur["version"] != a["version"]:
                    print(f"[v{a['version']} rank{a['rank']}] graceful change → v{cur['version']} world={cur['world_size']}", flush=True)
                    a = cur
                    rebuild_reason = "graceful"
                    break

                x, y = loader.next_batch()
                _, loss = model(x, y)
                loss.backward()
                optim.step()
                optim.zero_grad(set_to_none=True)
                step += 1

                if a["rank"] == 0 and step % args.log_every == 0:
                    now = time.time()
                    dt = (now - last_log) / args.log_every
                    last_log = now
                    print(f"[v{a['version']} rank0] step {step:6d} loss {loss.item():.4f} {dt*1000:.1f}ms/step", flush=True)

                if step % args.ckpt_every == 0:
                    save(args.ckpt_dir, step, model, optim)
                    prune(args.ckpt_dir, args.keep)
            else:
                done = True
        except Exception as e:
            rebuild_reason = f"abort:{type(e).__name__}"
            print(f"[v{a['version']} rank{a['rank']}] collective aborted: {type(e).__name__}: {e}", flush=True)

        del model, optim, loader
        torch.cuda.empty_cache()
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass

        if done:
            break

        if rebuild_reason and rebuild_reason.startswith("abort"):
            # we caught the abort before the hb thread published the new assignment;
            # block briefly until the new one shows up.
            cur = mgr.current()
            if cur is None or cur["version"] == a["version"]:
                cur = mgr.wait_for_new_assignment(a["version"], timeout=120.0)
            if cur is None:
                print(f"[{worker_id}] no new quorum within 120s, exiting", flush=True)
                mgr.stop()
                return 1
            a = cur

    mgr.stop()
    if a["rank"] == 0:
        print(f"[v{a['version']} rank0] done at step {step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
