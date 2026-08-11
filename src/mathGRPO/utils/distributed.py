from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Any, Dict

import torch
import torch.distributed as dist


@dataclass
class DistState:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    is_main: bool
    initialized: bool


def setup_distributed() -> DistState:
    """Reads RANK/LOCAL_RANK/WORLD_SIZE set by `torchrun`.

    Falls back to a single-process DistState (world_size=1, no process group)
    when those env vars are absent, so `python train.py ...` keeps working
    exactly as before.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return DistState(
            rank=0,
            local_rank=0,
            world_size=1,
            device=device,
            is_main=True,
            initialized=False,
        )

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}")
    return DistState(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        is_main=(rank == 0),
        initialized=True,
    )


def no_dist_state() -> DistState:
    """A no-op single-process DistState, for callers that don't wire one through."""
    return DistState(
        rank=0,
        local_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        is_main=True,
        initialized=False,
    )


def barrier(state: DistState) -> None:
    if state.initialized:
        dist.barrier()


def cleanup(state: DistState) -> None:
    if state.initialized:
        dist.destroy_process_group()


def all_reduce_mean_dict(stats: Dict[str, Any], state: DistState) -> Dict[str, Any]:
    """Averages numeric values in `stats` across ranks. No-op for single process."""
    if not state.initialized or state.world_size <= 1:
        return stats
    numeric_keys = [k for k, v in stats.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not numeric_keys:
        return stats
    values = torch.tensor([float(stats[k]) for k in numeric_keys], dtype=torch.float64, device=state.device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values /= state.world_size
    out = dict(stats)
    for k, v in zip(numeric_keys, values.tolist()):
        out[k] = v
    return out


def all_reduce_sum_dict(counts: Dict[str, Any], state: DistState) -> Dict[str, Any]:
    """Sums numeric values in `counts` across ranks (no averaging). No-op for single process."""
    if not state.initialized or state.world_size <= 1:
        return counts
    numeric_keys = [k for k, v in counts.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not numeric_keys:
        return counts
    values = torch.tensor([float(counts[k]) for k in numeric_keys], dtype=torch.float64, device=state.device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    out = dict(counts)
    for k, v in zip(numeric_keys, values.tolist()):
        out[k] = v
    return out


def sync_skip_decision(local_nonfinite: bool, state: DistState) -> bool:
    """Returns True (skip) if ANY rank saw a nonfinite loss/grad this minibatch.

    Required so every rank makes the identical skip/continue choice before
    calling (or not calling) the DDP-synced `.backward()` -- divergent choices
    across ranks would desync the collective and hang.
    """
    if not state.initialized or state.world_size <= 1:
        return local_nonfinite
    flag = torch.tensor([1.0 if local_nonfinite else 0.0], dtype=torch.float32, device=state.device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item() > 0.5)


def ddp_no_sync(ddp_model: torch.nn.Module):
    """Context manager: always suppresses DDP's per-backward gradient all-reduce.

    Every `.backward()` call in the RL update's minibatch loop is wrapped in
    this so DDP's automatic hook-based sync never fires; gradients accumulate
    locally as usual. `sync_grads(...)` is called explicitly and exactly once
    right before each optimizer step (both at clean grad-accumulation
    boundaries and in the trailing partial-accumulation flush), which is
    simpler and more robust than trying to predict which minibatch is the
    last one that will contribute to a given optimizer step. No-op for a
    plain (non-DDP-wrapped) model.
    """
    if not hasattr(ddp_model, "no_sync"):
        return contextlib.nullcontext()
    return ddp_model.no_sync()


def sync_grads(params, state: DistState) -> None:
    """All-reduces (averages) `.grad` across ranks for the given parameters.

    Pairs with `ddp_no_sync`: since DDP's automatic sync is always suppressed,
    this must be called once before every optimizer step to average the
    locally-accumulated gradients across ranks. No-op for single process.
    """
    if not state.initialized or state.world_size <= 1:
        return
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= state.world_size
