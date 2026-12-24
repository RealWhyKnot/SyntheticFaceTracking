from __future__ import annotations

from collections.abc import Callable
from typing import cast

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


def seed_all(seed: int) -> None:
    fn = cast("Callable[[int], object]", _lookup(torch, "manual_seed"))
    _ = fn(seed)


def backward(loss: Tensor) -> None:
    fn = cast("Callable[[], None]", _lookup(loss, "backward"))
    fn()


def step_optimiser(optimiser: torch.optim.Optimizer) -> None:
    fn = cast("Callable[[], object]", _lookup(optimiser, "step"))
    _ = fn()
