"""Composable hard & differentiable soft termination functions for DynaMimic locomotion.

Every termination function has the uniform signature ``fn(S, *, soft=False, **params)``:
- ``soft=False``: returns boolean ``terminated`` tensor (``True`` = episode ends).
- ``soft=True``: returns differentiable survival probability in ``(0, 1)`` for SHAC imagination.
"""

from __future__ import annotations

import importlib
import math
from typing import Any, Callable

import torch

from .config import TerminationTermCfg


def resolve_termination_fn(func: Callable[..., Any] | str) -> Callable[..., torch.Tensor]:
    if callable(func):
        return func
    mod_name, attr = func.split(":", 1)
    return getattr(importlib.import_module(mod_name), attr)


def base_height(
    S,
    *,
    soft: bool = False,
    min_height: float = 0.35,
    softness: float = 0.02,
    ground_z: torch.Tensor | None = None,
) -> torch.Tensor:
    z = S[0][..., 2] if ground_z is None else (S[0][..., 2] - ground_z)
    if soft:
        return torch.sigmoid((z - min_height) / softness)
    return z < min_height


def bad_orientation(
    S,
    *,
    soft: bool = False,
    max_tilt_deg: float = 60.0,
    softness: float = 0.04,
    ground_z: torch.Tensor | None = None,
) -> torch.Tensor:
    del ground_z
    up_z = S[1][..., 2, 2]
    min_cos = math.cos(math.radians(max_tilt_deg))
    if soft:
        return torch.sigmoid((up_z - min_cos) / softness)
    return up_z < min_cos


def default_terminations() -> dict[str, TerminationTermCfg]:
    return {
        "base_height": TerminationTermCfg(func=base_height, params={"min_height": 0.35}),
        "bad_orientation": TerminationTermCfg(func=bad_orientation, params={"max_tilt_deg": 60.0}),
    }


ActiveTerminationTerm = tuple[str, Callable[..., torch.Tensor], dict[str, float]]


def compile_termination_terms(
    terms: dict[str, TerminationTermCfg],
) -> tuple[ActiveTerminationTerm, ...]:
    return tuple((name, resolve_termination_fn(cfg.func), dict(cfg.params)) for name, cfg in terms.items())


def eval_termination(
    S,
    active_terms: tuple[ActiveTerminationTerm, ...],
    ground_z: torch.Tensor | None = None,
) -> torch.Tensor:
    if not active_terms:
        return torch.zeros(S[0].shape[:-1], dtype=torch.bool, device=S[0].device)
    out = active_terms[0][1](S, soft=False, ground_z=ground_z, **active_terms[0][2])
    for _, fn, params in active_terms[1:]:
        out = out | fn(S, soft=False, ground_z=ground_z, **params)
    return out


def eval_soft_termination(
    S,
    active_terms: tuple[ActiveTerminationTerm, ...],
    ground_z: torch.Tensor | None = None,
) -> torch.Tensor:
    if not active_terms:
        return torch.zeros(S[0].shape[:-1], dtype=S[0].dtype, device=S[0].device)
    alive = active_terms[0][1](S, soft=True, ground_z=ground_z, **active_terms[0][2])
    for _, fn, params in active_terms[1:]:
        alive = alive * fn(S, soft=True, ground_z=ground_z, **params)
    return 1.0 - alive
