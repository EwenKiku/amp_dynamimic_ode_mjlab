"""Adversarial Motion Priors (AMP): velocity-matched motion dataset & differentiable discriminator.

Ports the key improvements from ``amp_ppo_mjlab`` (strided temporal window, 70/30 velocity-matched
sliding-window sampling, sagittal mirroring, R1 gradient penalty, standing decoupling) and adds
smooth differentiable style rewards with optional spectral normalization for SHAC BPTT.
"""

from __future__ import annotations

import glob
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import autograd
from torch.nn.utils.parametrizations import spectral_norm

from .kinematics import Kinematics
from .motion import CONTROL_DT
from .networks import RunningNorm, run_mlp
from .robot import RobotSpec
from .rotations import mm3, mv3, quat_to_mat, so3_log


def disc_obs_dim(num_j: int, num_key_bodies: int) -> int:
    """Single-frame discriminator feature dimension: v_b(3) + w_b(3) + g_b(3) + q(J) + qd(J) + key_pos_b(3M)."""
    return 9 + 2 * num_j + 3 * num_key_bodies


def extract_disc_frame(
    S: tuple[torch.Tensor, ...],
    kin: Kinematics,
    key_tracked_idx: list[int],
) -> torch.Tensor:
    """Differentiable single-frame AMP discriminator features from state tuple ``S = (p, R, v, w, q, qd)``."""
    p, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    v_b = mv3(Rt, v)
    w_b = mv3(Rt, w)
    g_b = -R[..., 2, :]
    bp = kin.forward(p, R, v, w, q, qd)[0]
    key_p = bp[..., key_tracked_idx, :]  # (..., M, 3)
    key_b = mv3(Rt.unsqueeze(-3), key_p - p.unsqueeze(-2)).flatten(-2)
    return torch.cat((v_b, w_b, g_b, q, qd, key_b), dim=-1)


def _gumbel_max_choice(logits: torch.Tensor) -> torch.Tensor:
    u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
    g = -torch.log(-torch.log(u))
    return (logits + g).argmax(dim=-1)


def _swap_lr(name: str, l_tok: str, r_tok: str) -> str:
    if name.startswith(l_tok):
        return r_tok + name[len(l_tok) :]
    if name.startswith(r_tok):
        return l_tok + name[len(r_tok) :]
    if len(l_tok) > 2 and len(r_tok) > 2:
        return name.replace(l_tok, "\0").replace(r_tok, l_tok).replace("\0", r_tok)
    return name


class DiscMirror:
    """Sagittal-plane mirror for AMP discriminator trajectories ``(B, S, D)``."""

    def __init__(self, robot: RobotSpec, key_bodies: tuple[str, ...], device: str):
        l_tok, r_tok = robot.mirror_lr
        jnames = list(robot.joint_names)
        perm = [jnames.index(_swap_lr(n, l_tok, r_tok)) for n in jnames]
        if robot.mirror_sign is not None:
            sign = list(robot.mirror_sign)
        else:
            sign = [-1.0 if any(f"_{t}_" in n for t in ("roll", "yaw")) else 1.0 for n in jnames]
        self.J = len(jnames)
        self.M = len(key_bodies)
        self.j_perm = torch.tensor(perm, dtype=torch.long, device=device)
        self.j_sign = torch.tensor(sign, dtype=torch.float32, device=device)
        kb = list(key_bodies)
        self.k_perm = torch.tensor([kb.index(_swap_lr(b, l_tok, r_tok)) for b in kb], dtype=torch.long, device=device)
        self.v_sign = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32, device=device)
        self.w_sign = torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32, device=device)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        J, M = self.J, self.M
        v_b = x[..., 0:3] * self.v_sign
        w_b = x[..., 3:6] * self.w_sign
        g_b = x[..., 6:9] * self.v_sign
        q = x[..., 9 : 9 + J][..., self.j_perm] * self.j_sign
        qd = x[..., 9 + J : 9 + 2 * J][..., self.j_perm] * self.j_sign
        kp = x[..., 9 + 2 * J :].reshape(*x.shape[:-1], M, 3)
        kp = (kp[..., self.k_perm, :] * self.v_sign).reshape(*x.shape[:-1], 3 * M)
        return torch.cat((v_b, w_b, g_b, q, qd, kp), dim=-1)


class AMPMotionDataset:
    """GPU-resident AMP motion dataset with precomputed discriminator features & 70/30 velocity matching."""

    def __init__(
        self,
        motion_dir: str,
        robot: RobotSpec,
        kin: Kinematics,
        device: str,
        *,
        disc_obs_steps: int = 5,
        disc_obs_stride: int = 3,
        velocity_window_s: float = 1.0,
        velocity_stride_s: float = 0.25,
        velocity_scales: tuple[float, float, float] = (0.25, 0.25, 0.5),
        velocity_temperature: float = 0.5,
        uniform_ratio: float = 0.3,
        standing_threshold: float = 0.05,
        motion_weights: dict[str, float] | None = None,
    ):
        self.device = device
        self.J = robot.num_joints
        self.disc_obs_steps = int(disc_obs_steps)
        self.disc_obs_stride = int(disc_obs_stride)
        self.history_len = (self.disc_obs_steps - 1) * self.disc_obs_stride + 1
        self.velocity_window_s = float(velocity_window_s)
        self.velocity_stride_s = float(velocity_stride_s)
        self.velocity_scales = tuple(float(s) for s in velocity_scales)
        self.velocity_temperature = float(velocity_temperature)
        self.uniform_ratio = float(uniform_ratio)
        self.standing_threshold = float(standing_threshold)

        key_bodies = robot.key_bodies or (robot.foot_bodies + robot.wrist_bodies)
        assert len(key_bodies) > 0, "RobotSpec must specify key_bodies (or foot_bodies + wrist_bodies)"
        self.key_bodies = key_bodies
        tracked_names = [kin.body_names[i] for i in kin.tracked_idx]
        self.key_tracked_idx = [tracked_names.index(b) for b in key_bodies]
        self.disc_dim = disc_obs_dim(self.J, len(key_bodies))

        files = sorted(glob.glob(os.path.join(motion_dir, robot.motion_glob)))
        assert files, f"No motion files matching {robot.motion_glob} in {motion_dir}"

        weights_map = motion_weights or {}
        ps, Rs, vs, ws, qs, qds = [], [], [], [], [], []
        disc_feats, frame_vels = [], []
        starts, lengths, durations, dts, weights, names = [], [], [], [], [], []
        offset = 0

        for path in files:
            stem = Path(path).stem
            w_clip = float(weights_map.get(stem, 1.0)) if weights_map else 1.0
            if w_clip <= 0.0:
                continue
            rp_np, rq_np, q_np, fps = robot.load_motion(path)
            # Resample to 50 Hz (CONTROL_DT = 0.02 s) if native fps differs
            dt_src = 1.0 / float(fps)
            T_src = rp_np.shape[0]
            dur = (T_src - 1) * dt_src
            if T_src < 4 or dur < self.history_len * CONTROL_DT:
                continue

            if abs(float(fps) - 1.0 / CONTROL_DT) > 1e-2:
                n_out = max(4, int(round(dur / CONTROL_DT)) + 1)
                t_out = np.linspace(0.0, dur, n_out, dtype=np.float64)
                pos_f = t_out / dt_src
                i0 = np.clip(np.floor(pos_f).astype(np.int64), 0, T_src - 1)
                i1 = np.clip(i0 + 1, 0, T_src - 1)
                a = (pos_f - i0)[:, None].astype(np.float32)
                rp_np = (1.0 - a) * rp_np[i0] + a * rp_np[i1]
                q_np = (1.0 - a) * q_np[i0] + a * q_np[i1]
                q0, q1 = rq_np[i0], rq_np[i1]
                dot = np.sum(q0 * q1, axis=-1, keepdims=True)
                q1 = np.where(dot < 0.0, -q1, q1)
                rq_np = (1.0 - a) * q0 + a * q1
                rq_np = rq_np / np.clip(np.linalg.norm(rq_np, axis=-1, keepdims=True), 1e-8, None)

            T = rp_np.shape[0]
            p = torch.tensor(rp_np, dtype=torch.float32, device=device)
            rq = torch.tensor(rq_np, dtype=torch.float32, device=device)
            rq = rq / rq.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            R = quat_to_mat(rq)
            q = torch.tensor(q_np, dtype=torch.float32, device=device)

            # Forward finite differences matching amp_ppo_mjlab
            v = torch.empty_like(p)
            v[:-1] = (p[1:] - p[:-1]) / CONTROL_DT
            v[-1] = v[-2]
            w = torch.empty_like(p)
            w[:-1] = so3_log(mm3(R[1:], R[:-1].transpose(-1, -2))) / CONTROL_DT
            w[-1] = w[-2]
            qd = torch.empty_like(q)
            qd[:-1] = (q[1:] - q[:-1]) / CONTROL_DT
            qd[-1] = qd[-2]

            with torch.no_grad():
                feat = extract_disc_frame((p, R, v, w, q, qd), kin, self.key_tracked_idx)
            # Body-frame (vx, vy, wz) for velocity-matched sliding-window sampling
            fvel = torch.stack((feat[:, 0], feat[:, 1], feat[:, 5]), dim=-1)

            ps.append(p)
            Rs.append(R)
            vs.append(v)
            ws.append(w)
            qs.append(q)
            qds.append(qd)
            disc_feats.append(feat)
            frame_vels.append(fvel)
            starts.append(offset)
            lengths.append(T)
            durations.append((T - 1) * CONTROL_DT)
            dts.append(CONTROL_DT)
            weights.append(w_clip)
            names.append(stem)
            offset += T

        assert names, f"No valid AMP clips loaded from {motion_dir}"
        self.names = names
        self.num_motions = len(names)
        self.num_frames = offset
        self.root_p = torch.cat(ps, dim=0)
        self.root_R = torch.cat(Rs, dim=0)
        self.root_v = torch.cat(vs, dim=0)
        self.root_w = torch.cat(ws, dim=0)
        self.q = torch.cat(qs, dim=0)
        self.qd = torch.cat(qds, dim=0)
        self.disc_features = torch.cat(disc_feats, dim=0)
        self.frame_vel = torch.cat(frame_vels, dim=0)

        self.motion_start_indices = torch.tensor(starts, dtype=torch.long, device=device)
        self.motion_num_frames = torch.tensor(lengths, dtype=torch.long, device=device)
        self.motion_durations = torch.tensor(durations, dtype=torch.float32, device=device)
        self.motion_dt = torch.tensor(dts, dtype=torch.float32, device=device)
        self.motion_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        self.motion_weights = self.motion_weights / self.motion_weights.sum().clamp_min(1e-12)

        # Temporal offsets (oldest -> newest): e.g. [-12, -9, -6, -3, 0] * 0.02s
        self.step_offsets = (
            torch.arange(-(self.disc_obs_steps - 1), 1, device=device, dtype=torch.float32)
            * (self.disc_obs_stride * CONTROL_DT)
        )
        self.min_sample_time = float(-self.step_offsets[0].item())

        self._build_velocity_segments()

    def _build_velocity_segments(self) -> None:
        ids, starts, ends, means = [], [], [], []
        for m in range(self.num_motions):
            begin = int(self.motion_start_indices[m].item())
            intervals = int(self.motion_num_frames[m].item()) - 1
            dt = float(self.motion_dt[m].item())
            width = min(intervals, max(1, round(self.velocity_window_s / dt)))
            stride = max(1, round(self.velocity_stride_s / dt))
            last = intervals - width
            offsets = list(range(0, last + 1, stride))
            if offsets[-1] != last:
                offsets.append(last)
            first = torch.tensor(offsets, device=self.device, dtype=torch.long)
            end = first + width
            vel = self.frame_vel[begin : begin + intervals]
            prefix = torch.cat((vel.new_zeros((1, 3)), vel.cumsum(dim=0)), dim=0)
            means.append((prefix[end] - prefix[first]) / float(width))
            ids.append(torch.full_like(first, m))
            starts.append(first.float() * dt)
            ends.append(end.float() * dt)

        self.segment_motion_ids = torch.cat(ids)
        self.segment_t0 = torch.cat(starts)
        self.segment_t1 = torch.cat(ends)
        self.segment_vel = torch.cat(means)

        # Precompute legal sampling bounds & span-normalized prior
        lo = self.segment_t0.clamp_min(self.min_sample_time)
        hi = self.segment_t1.minimum(self.motion_durations[self.segment_motion_ids])
        usable = hi >= lo - 1e-6
        moving = (self.segment_vel[:, :2].norm(dim=-1) >= self.standing_threshold) | (
            self.segment_vel[:, 2].abs() >= self.standing_threshold
        )
        if (usable & moving).any():
            usable = usable & moving
        assert usable.any(), "No usable moving AMP segments found in dataset"
        span = (hi - lo).clamp_min(1e-6)
        usable_span = usable.float() * span
        clip_span = torch.zeros_like(self.motion_weights).scatter_add_(0, self.segment_motion_ids, usable_span)
        prior = usable_span * self.motion_weights[self.segment_motion_ids] / clip_span[self.segment_motion_ids].clamp_min(1e-8)
        prior = prior / prior.sum().clamp_min(1e-12)
        self._seg_lo = lo
        self._seg_hi = hi
        self._seg_valid = usable & (prior > 0)
        self._seg_prior = prior
        self._seg_log_prior = torch.log(prior.clamp_min(1e-12))
        self._vel_scale = torch.tensor(self.velocity_scales, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def sample_velocity_matched(self, velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Hybrid 70/30 velocity-matched + uniform clip sampling (CUDA-graph safe, zero host sync)."""
        B = velocity.shape[0]
        dev = self.device
        # Gumbel-Max soft matching across all rows (branchless for CUDA-graph compatibility)
        diff = (velocity[:, None, :] - self.segment_vel[None, :, :]) / self._vel_scale
        dist_sq = diff.square().sum(dim=-1)
        logits = -0.5 * dist_sq / (self.velocity_temperature * self.velocity_temperature) + self._seg_log_prior[None, :]
        logits = logits.masked_fill(~self._seg_valid[None, :], -1e9)
        matched = _gumbel_max_choice(logits)

        uniform = torch.multinomial(self._seg_prior, num_samples=B, replacement=True)
        is_standing = (velocity[:, :2].norm(dim=-1) < self.standing_threshold) & (
            velocity[:, 2].abs() < self.standing_threshold
        )
        use_uniform = (torch.rand(B, device=dev) < self.uniform_ratio) | is_standing
        choice = torch.where(use_uniform, uniform, matched)

        start = self._seg_lo[choice]
        end = self._seg_hi[choice].maximum(start)
        times = start + torch.rand_like(start) * (end - start)
        return self.segment_motion_ids[choice], times

    @torch.no_grad()
    def sample_disc_trajectories(self, velocity: torch.Tensor) -> torch.Tensor:
        """Sample interpolated reference discriminator windows of shape ``(B, S, disc_dim)``."""
        motion_ids, times = self.sample_velocity_matched(velocity)
        B = motion_ids.shape[0]
        S = self.step_offsets.shape[0]
        frame_times = (times[:, None] + self.step_offsets[None, :]).reshape(-1)
        mids = motion_ids.repeat_interleave(S)
        dur = self.motion_durations[mids].clamp_min(1e-6)
        n = self.motion_num_frames[mids]
        pos = (frame_times / dur).clamp(0.0, 1.0) * (n - 1).float()
        idx0 = pos.long()
        idx1 = torch.minimum(idx0 + 1, n - 1)
        blend = (pos - idx0.float()).unsqueeze(-1)
        base = self.motion_start_indices[mids]
        feat = torch.lerp(self.disc_features[base + idx0], self.disc_features[base + idx1], blend)
        return feat.view(B, S, self.disc_dim)

    @torch.no_grad()
    def sample_reset_states(self, n: int) -> tuple[torch.Tensor, ...]:
        """Sample random reference states (p, R, v, w, q, qd) for RSI locomotion resets."""
        choice = torch.multinomial(self._seg_prior, num_samples=n, replacement=True)
        mids = self.segment_motion_ids[choice]
        start = self._seg_lo[choice]
        end = self._seg_hi[choice].maximum(start)
        t = start + torch.rand_like(start) * (end - start)
        dur = self.motion_durations[mids].clamp_min(1e-6)
        nf = self.motion_num_frames[mids]
        idx = self.motion_start_indices[mids] + ((t / dur).clamp(0.0, 1.0) * (nf - 1).float()).long()
        return (
            self.root_p[idx],
            self.root_R[idx],
            self.root_v[idx],
            self.root_w[idx],
            self.q[idx],
            self.qd[idx],
        )


class AMPDiscriminator(nn.Module):
    """Differentiable LSGAN AMP Discriminator with optional Spectral Norm & R1 gradient penalty."""

    def __init__(
        self,
        obs_dim: int,
        num_steps: int = 5,
        hidden: tuple[int, ...] = (1024, 512, 256),
        style_reward_scale: float = 15.0,
        use_spectral_norm: bool = True,
        smooth_beta: float = 10.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_steps = num_steps
        self.in_dim = obs_dim * num_steps
        self.style_reward_scale = float(style_reward_scale)
        self.smooth_beta = float(smooth_beta)
        self.obs_norm = RunningNorm(obs_dim, max_count=1e8, eps=1e-2)

        def _lin(d_in: int, d_out: int) -> nn.Module:
            layer = nn.Linear(d_in, d_out)
            return spectral_norm(layer) if use_spectral_norm else layer

        layers: list[nn.Module] = []
        d = self.in_dim
        for h in hidden:
            layers.append(_lin(d, h))
            layers.append(nn.SiLU())
            d = h
        self.trunk = nn.Sequential(*layers)
        self.head = _lin(d, 1)

    def normalize(self, disc_obs: torch.Tensor) -> torch.Tensor:
        """Normalize ``(..., S, D)`` per-frame and flatten to ``(..., S * D)``."""
        normed = self.obs_norm(disc_obs)
        return normed.reshape(*disc_obs.shape[:-2], self.in_dim)

    def forward_normed(self, x_flat: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.head, run_mlp(self.trunk, x_flat)).squeeze(-1)

    def forward(self, disc_obs: torch.Tensor) -> torch.Tensor:
        return self.forward_normed(self.normalize(disc_obs))

    def style_reward(
        self,
        disc_obs: torch.Tensor,
        dt: float = CONTROL_DT,
        grad_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute smooth LSGAN style reward ``(...,)`` and raw score ``(...,)``.

        When ``grad_scale > 0`` and ``disc_obs.requires_grad`` is True (during SHAC imagination),
        first-order style gradients flow smoothly back to the policy scaled by ``grad_scale``.
        """
        score = self.forward(disc_obs)
        raw = 1.0 - 0.25 * (score - 1.0).square()
        # Smooth non-negative mapping: avoids zero-gradient dead zone at raw <= 0 during BPTT
        rew = F.softplus(raw, beta=self.smooth_beta)
        r_style = dt * self.style_reward_scale * rew
        if grad_scale <= 0.0:
            r_style = r_style.detach()
        elif grad_scale < 1.0:
            r_style = r_style.detach() + grad_scale * (r_style - r_style.detach())
        return r_style, score

    def style_reward_seq(
        self,
        disc_seq: torch.Tensor,
        win_idx: torch.Tensor,
        dt: float = CONTROL_DT,
        grad_scale: float = 1.0,
        chunk_size: int = 8,
    ) -> torch.Tensor:
        """Compute strided-window style rewards ``(H, B)`` from ``disc_seq (disc_hist - 1 + H, B, D)``."""
        if grad_scale > 0.0:
            disc_win = disc_seq[win_idx].permute(0, 2, 1, 3)
            return self.style_reward(disc_win, dt=dt, grad_scale=grad_scale)[0]
        H = win_idx.shape[0]
        chunks = [
            self.style_reward(
                disc_seq[win_idx[t0 : t0 + chunk_size]].permute(0, 2, 1, 3),
                dt=dt,
                grad_scale=0.0,
            )[0]
            for t0 in range(0, H, chunk_size)
        ]
        return torch.cat(chunks, dim=0)

    def compute_grad_penalty(self, demo_norm_flat: torch.Tensor, scale: float = 10.0) -> torch.Tensor:
        """R1 zero-centered gradient penalty on normalized demonstration trajectories."""
        x = demo_norm_flat.detach().requires_grad_(True)
        d = self.forward_normed(x)
        grad = autograd.grad(
            outputs=d.sum(),
            inputs=x,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return scale * grad.square().sum(dim=-1).mean()
