"""Composable, differentiable pure-tensor reward functions for DynaMimic AMP locomotion.

Every reward term has the uniform signature ``fn(ctx: RewardCtx, **params) -> Tensor`` and is
attached directly in ``env_cfg.py`` via ``RewardTermCfg(func=..., weight=..., params=...)``.
There are no hardcoded reward-name branches; ``torch.compile`` unrolls the active term tuple
at compile time into a single fused Triton graph with zero Python overhead.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, NamedTuple

import torch

from .config import RewardTermCfg
from .rotations import mv3, yaw_mat


def is_standing_cmd(cmd: torch.Tensor, threshold: float = 0.05) -> torch.Tensor:
    return (cmd[..., :2].norm(dim=-1) < threshold) & (cmd[..., 2].abs() < threshold)


def _foot_reward(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Mark a reward function as requiring foot contact forces & foot velocities."""
    fn.needs_foot = True  # type: ignore[attr-defined]
    return fn


def resolve_reward_fn(func: Callable[..., Any] | str) -> Callable[..., torch.Tensor]:
    """Resolve either a direct callable or a ``'module:name'`` string to a reward function."""
    if callable(func):
        return func
    mod_name, attr = func.split(":", 1)
    return getattr(importlib.import_module(mod_name), attr)


class RewardCtx(NamedTuple):
    """Precomputed shared tensors passed to every differentiable reward function."""

    p: torch.Tensor
    R: torch.Tensor
    v: torch.Tensor
    w: torch.Tensor
    q: torch.Tensor
    qd: torch.Tensor
    v_yaw: torch.Tensor
    w_b: torch.Tensor
    g_b: torch.Tensor
    cmd: torch.Tensor
    a: torch.Tensor
    a_prev: torch.Tensor
    default_q: torch.Tensor
    stand_joint_w: torch.Tensor
    soft_lo: torch.Tensor
    soft_hi: torch.Tensor
    fp: torch.Tensor | None
    fR: torch.Tensor | None
    fv: torch.Tensor | None
    fz: torch.Tensor | None
    fxy: torch.Tensor | None
    foot_ground_z: torch.Tensor | None
    heightfield: Any
    total_weight: float


def _progress_gate(
    v_yaw: torch.Tensor,
    w: torch.Tensor,
    cmd: torch.Tensor,
    command_threshold: float = 0.05,
    min_progress_ratio: float = 0.25,
) -> torch.Tensor:
    """Smooth [0, 1] gate rewarding progress along commanded linear/yaw velocity (blocks stepping in place)."""
    cmd_speed = torch.sqrt((cmd[..., :2] ** 2).sum(-1) + 1e-12)
    lin_dir = cmd[..., :2] / cmd_speed.unsqueeze(-1)
    lin_req = (cmd_speed * max(min_progress_ratio, 1e-6)).clamp_min(command_threshold)
    lin_gate = torch.where(
        cmd_speed >= command_threshold,
        ((v_yaw[..., :2] * lin_dir).sum(-1) / lin_req).clamp(0.0, 1.0),
        torch.zeros_like(cmd_speed),
    )
    cmd_yaw = cmd[..., 2].abs()
    yaw_req = (cmd_yaw * max(min_progress_ratio, 1e-6)).clamp_min(command_threshold)
    yaw_gate = torch.where(
        cmd_yaw >= command_threshold,
        ((w[..., 2] * cmd[..., 2].sign()) / yaw_req).clamp(0.0, 1.0),
        torch.zeros_like(cmd_yaw),
    )
    return torch.maximum(lin_gate, yaw_gate)


# ---------------------------------------------------------------------------
# Differentiable reward functions: uniform signature (ctx: RewardCtx, **params)
# ---------------------------------------------------------------------------


def track_lin_vel_xy_exp(ctx: RewardCtx, std: float = 0.5) -> torch.Tensor:
    e_lin = ((ctx.v_yaw[..., :2] - ctx.cmd[..., :2]) ** 2).sum(-1)
    return torch.exp(-e_lin / (std * std))


def track_lin_vel_xy_l1(ctx: RewardCtx) -> torch.Tensor:
    e_lin = ((ctx.v_yaw[..., :2] - ctx.cmd[..., :2]) ** 2).sum(-1)
    return torch.sqrt(e_lin + 1e-2)


def track_ang_vel_z_exp(ctx: RewardCtx, std: float = 0.3) -> torch.Tensor:
    e_ang = (ctx.w[..., 2] - ctx.cmd[..., 2]) ** 2
    return torch.exp(-e_ang / (std * std))


def is_alive(ctx: RewardCtx) -> torch.Tensor:
    return torch.ones_like(ctx.v_yaw[..., 0])


def commanded_still(ctx: RewardCtx, standing_threshold: float = 0.05) -> torch.Tensor:
    m_still = is_standing_cmd(ctx.cmd, standing_threshold).float()
    return m_still * ((ctx.v_yaw[..., :2] ** 2).sum(-1) + 0.5 * (ctx.w[..., 2] ** 2))


def stand_still_posture(
    ctx: RewardCtx,
    standing_threshold: float = 0.05,
    arm_scale: float = 0.5,
    hip_roll_scale: float = 3.0,
) -> torch.Tensor:
    del arm_scale, hip_roll_scale  # baked into ctx.stand_joint_w at MDP init
    m_still = is_standing_cmd(ctx.cmd, standing_threshold).float()
    dq = ctx.q - ctx.default_q
    return m_still * (ctx.stand_joint_w * (torch.sqrt(dq * dq + 1e-4) - 1e-2)).sum(-1)


def lin_vel_z_l2(ctx: RewardCtx) -> torch.Tensor:
    return ctx.v[..., 2] ** 2


def ang_vel_xy_l2(ctx: RewardCtx) -> torch.Tensor:
    return ctx.w_b[..., 0] ** 2 + ctx.w_b[..., 1] ** 2


def flat_orientation_l2(ctx: RewardCtx) -> torch.Tensor:
    return ctx.g_b[..., 0] ** 2 + ctx.g_b[..., 1] ** 2


def joint_vel_l2(ctx: RewardCtx) -> torch.Tensor:
    return (ctx.qd**2).sum(-1)


def action_rate_l2(ctx: RewardCtx) -> torch.Tensor:
    return ((ctx.a - ctx.a_prev) ** 2).sum(-1)


def joint_pos_limits(ctx: RewardCtx, soft_limit_factor: float = 0.9) -> torch.Tensor:
    del soft_limit_factor  # baked into ctx.soft_lo / ctx.soft_hi at MDP init
    return (torch.relu(ctx.q - ctx.soft_hi) + torch.relu(ctx.soft_lo - ctx.q)).sum(-1)


@_foot_reward
def feet_slide(ctx: RewardCtx, contact_force_threshold: float = 10.0) -> torch.Tensor:
    assert ctx.fv is not None and ctx.fz is not None
    c_foot = torch.sigmoid((ctx.fz - contact_force_threshold) / 5.0)
    slip = torch.sqrt((ctx.fv[..., :2] ** 2).sum(-1) + 1e-6)
    return (c_foot * slip).sum(-1)


@_foot_reward
def feet_stumble(ctx: RewardCtx, stumble_ratio: float = 5.0) -> torch.Tensor:
    assert ctx.fxy is not None and ctx.fz is not None
    stumble = torch.relu(ctx.fxy - stumble_ratio * ctx.fz.clamp_min(0.0)) / max(ctx.total_weight, 1.0)
    return stumble.sum(-1)


@_foot_reward
def landing_velocity(ctx: RewardCtx, contact_force_threshold: float = 10.0) -> torch.Tensor:
    assert ctx.fv is not None and ctx.fz is not None
    c_foot = torch.sigmoid((ctx.fz - contact_force_threshold) / 5.0)
    land_vz = torch.relu(-ctx.fv[..., 2]) ** 2
    return (c_foot * land_vz).sum(-1)


@_foot_reward
def feet_clearance(
    ctx: RewardCtx,
    target_height: float = 0.08,
    foot_height_offset: float = 0.05,
    contact_force_threshold: float = 10.0,
    command_threshold: float = 0.05,
    min_progress_ratio: float = 0.25,
) -> torch.Tensor:
    """Reward lifting the swinging foot toward ``target_height`` above ground, gated by command progress."""
    assert ctx.fp is not None and ctx.fz is not None
    swing = 1.0 - torch.sigmoid((ctx.fz - contact_force_threshold) / 5.0)
    z_rel = ctx.fp[..., 2] if ctx.foot_ground_z is None else (ctx.fp[..., 2] - ctx.foot_ground_z)
    clearance = (z_rel - foot_height_offset).clamp_min(0.0)
    lift = torch.tanh(2.0 * clearance / max(target_height, 1e-3))
    gate = _progress_gate(ctx.v_yaw, ctx.w, ctx.cmd, command_threshold, min_progress_ratio)
    upright = ctx.R[..., 2, 2].clamp(0.0, 1.0)
    return gate * upright * (swing * lift).sum(-1)


@_foot_reward
def feet_edge(
    ctx: RewardCtx,
    toe_offset: float = 0.10,
    heel_offset: float = 0.08,
    width_offset: float = 0.04,
    edge_threshold: float = 0.025,
    scale: float = 0.05,
    contact_force_threshold: float = 10.0,
) -> torch.Tensor:
    """Penalize landing on stair edges or stepping-stone borders where toe/heel/sides overhang a height drop."""
    if ctx.heightfield is None or ctx.fp is None or ctx.fR is None or ctx.fz is None or ctx.foot_ground_z is None:
        return torch.zeros_like(ctx.v_yaw[..., 0])
    fx = ctx.fR[..., :2, 0]  # foot forward XY (..., 2, 2)
    fy = ctx.fR[..., :2, 1]  # foot lateral XY (..., 2, 2)
    xy_c = ctx.fp[..., :2]
    pts = torch.stack(
        (
            xy_c + toe_offset * fx,
            xy_c - heel_offset * fx,
            xy_c + width_offset * fy,
            xy_c - width_offset * fy,
        ),
        dim=-2,
    )  # (..., 2, 4, 2)
    h_pts = ctx.heightfield.query_height(pts)  # (..., 2, 4)
    dh_max = (h_pts - ctx.foot_ground_z.unsqueeze(-1)).abs().amax(dim=-1)  # (..., 2)
    edge_err = torch.tanh(torch.relu(dh_max - edge_threshold) / max(scale, 1e-3))
    c_foot = torch.sigmoid((ctx.fz - contact_force_threshold) / 5.0)
    return (c_foot * edge_err).sum(-1)


@_foot_reward
def feet_stair_clearance(
    ctx: RewardCtx,
    toe_offset: float = 0.12,
    ahead_offset: float = 0.20,
    margin: float = 0.045,
    foot_height_offset: float = 0.05,
    step_threshold: float = 0.02,
    scale: float = 0.06,
    contact_force_threshold: float = 10.0,
    standing_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize swing-foot toe penetration / insufficient clearance above upcoming stair risers (zero on flat ground)."""
    if ctx.heightfield is None or ctx.fp is None or ctx.fR is None or ctx.fz is None or ctx.foot_ground_z is None:
        return torch.zeros_like(ctx.v_yaw[..., 0])
    fx = ctx.fR[..., :2, 0]  # foot forward XY (..., 2, 2)
    xy_c = ctx.fp[..., :2]
    pts = torch.stack(
        (
            xy_c,
            xy_c + toe_offset * fx,
            xy_c + ahead_offset * fx,
        ),
        dim=-2,
    )  # (..., 2, 3, 2)
    h_pts = ctx.heightfield.query_height(pts)  # (..., 2, 3)
    h_ahead = h_pts.amax(dim=-1)
    h_min = h_pts.amin(dim=-1)
    # Active only near actual terrain height jumps (strictly 0 on flat ground)
    step_gate = torch.tanh(torch.relu(h_ahead - h_min - step_threshold) / 0.03)
    foot_bottom_z = ctx.fp[..., 2] - foot_height_offset
    pen = torch.relu((h_ahead + margin) - foot_bottom_z)
    pen_norm = torch.tanh(pen / max(scale, 1e-3))
    swing = 1.0 - torch.sigmoid((ctx.fz - contact_force_threshold) / 5.0)
    moving = (1.0 - is_standing_cmd(ctx.cmd, standing_threshold).float()).unsqueeze(-1)
    return (moving * swing * step_gate * pen_norm).sum(-1)


@_foot_reward
def single_support(
    ctx: RewardCtx,
    contact_force_threshold: float = 10.0,
    standing_threshold: float = 0.05,
) -> torch.Tensor:
    assert ctx.fz is not None
    m_still = is_standing_cmd(ctx.cmd, standing_threshold).float()
    c_foot = torch.sigmoid((ctx.fz - contact_force_threshold) / 5.0)
    return (1.0 - m_still) * ((c_foot[..., 0] - c_foot[..., 1]) ** 2)


# ---------------------------------------------------------------------------
# Generic term compilation & evaluation (zero hardcoded reward names)
# ---------------------------------------------------------------------------

ActiveRewardTerm = tuple[str, Callable[..., torch.Tensor], float, dict[str, float], bool]


def compile_reward_terms(rewards: dict[str, RewardTermCfg]) -> tuple[ActiveRewardTerm, ...]:
    """Resolve and filter active (non-zero weight) reward terms once at startup."""
    active: list[ActiveRewardTerm] = []
    for name, cfg in rewards.items():
        if cfg.weight == 0.0:
            continue
        fn = resolve_reward_fn(cfg.func)
        active.append((name, fn, float(cfg.weight), dict(cfg.params), bool(getattr(fn, "needs_foot", False))))
    return tuple(active)


def compute_reward_terms(
    S,
    cmd: torch.Tensor,
    a: torch.Tensor,
    a_prev: torch.Tensor,
    active_terms: tuple[ActiveRewardTerm, ...],
    *,
    default_q: torch.Tensor,
    stand_joint_w: torch.Tensor,
    soft_lo: torch.Tensor,
    soft_hi: torch.Tensor,
    kin,
    feet_idx: list[int],
    foot_forces: torch.Tensor | None = None,
    total_weight: float = 300.0,
    heightfield=None,
) -> dict[str, torch.Tensor]:
    """Evaluate all active reward terms dynamically from ``active_terms`` (per-second units)."""
    p, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    Ht = yaw_mat(R).transpose(-1, -2)
    v_yaw = mv3(Ht, v)
    w_b = mv3(Rt, w)
    g_b = -R[..., 2, :]

    fp = fR = fv = fz = fxy = foot_ground_z = None
    if foot_forces is not None and any(needs_foot for _, _, _, _, needs_foot in active_terms):
        bp, bR, bv, _ = kin.forward(p, R, v, w, q, qd)
        fp = bp[..., feet_idx, :]
        fR = bR[..., feet_idx, :, :]
        fv = bv[..., feet_idx, :]
        fz = foot_forces[..., 2]
        fxy = torch.sqrt((foot_forces[..., :2] ** 2).sum(-1) + 1e-6)
        if heightfield is not None:
            foot_ground_z = heightfield.query_height(fp[..., :2])

    ctx = RewardCtx(
        p=p, R=R, v=v, w=w, q=q, qd=qd,
        v_yaw=v_yaw, w_b=w_b, g_b=g_b,
        cmd=cmd, a=a, a_prev=a_prev,
        default_q=default_q, stand_joint_w=stand_joint_w,
        soft_lo=soft_lo, soft_hi=soft_hi,
        fp=fp, fR=fR, fv=fv, fz=fz, fxy=fxy,
        foot_ground_z=foot_ground_z, heightfield=heightfield, total_weight=total_weight,
    )

    terms: dict[str, torch.Tensor] = {}
    for name, fn, weight, params, needs_foot in active_terms:
        if needs_foot and fz is None:
            continue
        terms[name] = weight * fn(ctx, **params)
    return terms
