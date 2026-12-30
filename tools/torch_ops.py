from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Protocol, cast

import torch
from torch import Tensor


def _lookup(owner: object, name: str) -> object:
    return getattr(owner, name)


def rfft(values: Tensor, size: int, dim: int = -1) -> Tensor:
    fn = cast("Callable[..., Tensor]", _lookup(torch.fft, "rfft"))
    return fn(values, n=size, dim=dim)


def irfft(values: Tensor, size: int, dim: int = -1) -> Tensor:
    fn = cast("Callable[..., Tensor]", _lookup(torch.fft, "irfft"))
    return fn(values, n=size, dim=dim)


def rfftfreq(count: int, sample_rate: int, device: torch.device) -> Tensor:
    fn = cast("Callable[..., Tensor]", _lookup(torch.fft, "rfftfreq"))
    return fn(count, d=1.0 / sample_rate, device=device)


def autocast_bf16(device: torch.device, enabled: bool) -> contextlib.AbstractContextManager[object]:
    if not enabled or device.type != "cuda":
        return contextlib.nullcontext()
    fn = cast("Callable[..., contextlib.AbstractContextManager[object]]", _lookup(torch.amp, "autocast"))
    return fn("cuda", dtype=torch.bfloat16)


def autocast_fp16(device: torch.device, enabled: bool) -> contextlib.AbstractContextManager[object]:
    if not enabled or device.type != "cuda":
        return contextlib.nullcontext()
    fn = cast("Callable[..., contextlib.AbstractContextManager[object]]", _lookup(torch.amp, "autocast"))
    return fn("cuda", dtype=torch.float16)


class _PlanCache(Protocol):
    max_size: int


def configure_cuda() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cache = cast("_PlanCache", _lookup(torch.backends.cuda, "cufft_plan_cache"))
    cache.max_size = 16


def seed_all(seed: int) -> None:
    fn = cast("Callable[[int], object]", _lookup(torch, "manual_seed"))
    _ = fn(seed)


def backward(loss: Tensor) -> None:
    fn = cast("Callable[[], None]", _lookup(loss, "backward"))
    fn()


def step_optimiser(optimiser: torch.optim.Optimizer) -> None:
    fn = cast("Callable[[], object]", _lookup(optimiser, "step"))
    _ = fn()


def from_numpy(array: object) -> Tensor:
    fn = cast("Callable[[object], Tensor]", _lookup(torch, "from_numpy"))
    return fn(array)
