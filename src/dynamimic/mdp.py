"""Differentiable MDP for velocity-conditioned AMP humanoid locomotion."""

from __future__ import annotations

import re

import torch

from .config import ObservationCfg, RewardTermCfg, TerminationTermCfg
from .kinematics import Kinematics
from .motion import CONTROL_DT
from .rewards import compile_reward_terms, compute_reward_terms, is_standing_cmd
from .robot import RobotSpec
from .rotations import mv3, yaw_mat
from .terrains import make_scan_grid
from .terminations import (
    compile_termination_terms,
    default_terminations,
    eval_soft_termination,
    eval_termination,
)

MAX_STEP_REWARD = 8.5 * CONTROL_DT  # approx upper bound for normalized logging


def state_dim(num_j: int) -> int:
    return 3 + 9 + 3 + 3 + num_j + num_j


def obs_dim(num_j: int) -> int:
    """[q - default_q - dq0 (J), qd (J), w_b (3), g_b (3), a_prev (J), cmd (3)]."""
    return 3 * num_j + 9


def inv_dim(num_j: int) -> int:
    return 10 + 2 * num_j


def obs_noise(cfg: ObservationCfg, num_j: int) -> torch.Tensor:
    if not cfg.enable_corruption:
        return torch.zeros(obs_dim(num_j), dtype=torch.float32)
    return torch.tensor(
        [cfg.noise_joint_pos] * num_j
        + [cfg.noise_joint_vel] * num_j
        + [cfg.noise_ang_vel] * 3
        + [cfg.noise_gravity] * 3
        + [0.0] * num_j
        + [0.0] * 3,
        dtype=torch.float32,
    )


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, R.flatten(-2), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 18) // 2
    p = x[..., 0:3]
    R = x[..., 3:12].unflatten(-1, (3, 3))
    v = x[..., 12:15]
    w = x[..., 15:18]
    q = x[..., 18 : 18 + J]
    qd = x[..., 18 + J : 18 + 2 * J]
    return p, R, v, w, q, qd


def invariant_features(S, ground_z: torch.Tensor | None = None) -> torch.Tensor:
    """Heading-invariant robot state (relative height, gravity, body linear/angular velocities, joint pos/vel)."""
    p, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    h = p[..., 2:3] if ground_z is None else (p[..., 2:3] - ground_z.unsqueeze(-1))
    return torch.cat((h, -R[..., 2, :], mv3(Rt, v), mv3(Rt, w), q, qd), -1)


class MDP:
    def __init__(
        self,
        kin: Kinematics,
        robot: RobotSpec,
        default_q: torch.Tensor,
        xi_dim: int,
        obs_cfg: ObservationCfg = ObservationCfg(),
        rew_cfg: dict[str, RewardTermCfg] | None = None,
        term_cfg: dict[str, TerminationTermCfg] | None = None,
        heightfield=None,
    ):
        self.kin = kin
        self.robot = robot
        self.obs_cfg = obs_cfg
        self.heightfield = heightfield
        self.rew_cfg: dict[str, RewardTermCfg] = dict(rew_cfg) if rew_cfg is not None else {}
        self._active_rewards = compile_reward_terms(self.rew_cfg)
        self.term_cfg: dict[str, TerminationTermCfg] = (
            dict(term_cfg) if term_cfg is not None else default_terminations()
        )
        self._active_terms = compile_termination_terms(self.term_cfg)
        still_t = self.rew_cfg.get("commanded_still")
        self.standing_threshold = float(still_t.params.get("standing_threshold", 0.05)) if still_t else 0.05
        self.default_q = default_q

        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        lim_t = self.rew_cfg.get("joint_pos_limits")
        sf = float(lim_t.params.get("soft_limit_factor", 0.9)) if lim_t else 0.9
        self.soft_lo, self.soft_hi = mid - half * sf, mid + half * sf

        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.obs_dim = obs_dim(J)
        self.xi_dim = xi_dim
        self.scan_cfg = obs_cfg.height_scan
        self.scan_dim = self.scan_cfg.num_points
        self.scan_shape = self.scan_cfg.grid_shape
        self.scan_offsets = make_scan_grid(self.scan_cfg, str(dev)) if self.scan_dim > 0 else None
        self.critic_dim = inv_dim(J) + 4 + xi_dim + (4 if heightfield is not None else 0) + self.scan_dim
        self.obs_noise = obs_noise(obs_cfg, J).to(dev)

        tracked_names = [kin.body_names[i] for i in kin.tracked_idx]
        self.feet = [tracked_names.index(b) for b in robot.foot_bodies if b in tracked_names]
        assert len(self.feet) == 2, f"Expected 2 foot_bodies in tracked_bodies, got {robot.foot_bodies}"

        key_bodies = robot.key_bodies or (robot.foot_bodies + robot.wrist_bodies)
        self.key_tracked_idx = [tracked_names.index(b) for b in key_bodies]

        # Per-joint weights for stand_still_posture
        pose_t = self.rew_cfg.get("stand_still_posture")
        arm_s = float(pose_t.params.get("arm_scale", 0.5)) if pose_t else 0.5
        hip_s = float(pose_t.params.get("hip_roll_scale", 3.0)) if pose_t else 3.0
        stand_w = []
        for name in robot.joint_names:
            if re.fullmatch(r".*_(shoulder_.*|elbow|wrist)_joint", name):
                stand_w.append(arm_s)
            elif re.fullmatch(r".*_hip_roll_joint", name):
                stand_w.append(hip_s)
            else:
                stand_w.append(1.0)
        self.stand_joint_w = torch.tensor(stand_w, dtype=torch.float32, device=dev)

    def set_heightfield(self, heightfield) -> None:
        """Attach a GPU ``HeightField`` after simulator compilation and update ``critic_dim``."""
        self.heightfield = heightfield
        self.critic_dim = inv_dim(self.num_j) + 4 + self.xi_dim + (4 if heightfield is not None else 0) + self.scan_dim

    def height_scan(self, S, *, noisy: bool = False) -> torch.Tensor | None:
        """Differentiable robot-heading-frame local heightmap scan (``None`` when disabled)."""
        if self.scan_dim == 0 or self.scan_offsets is None:
            return None
        p, R = S[0], S[1]
        lo, hi = self.scan_cfg.clip_range
        if self.heightfield is not None:
            scan = self.heightfield.query_scan(p, R, self.scan_offsets, (lo, hi))
        else:
            scan = (-p[..., 2:3]).expand(*p.shape[:-1], self.scan_dim).clamp(lo, hi)
        if noisy and self.obs_cfg.enable_corruption:
            if self.scan_cfg.noise_std > 0:
                scan = scan + torch.randn_like(scan) * self.scan_cfg.noise_std
            if self.scan_cfg.drift_std > 0:
                scan = scan + torch.randn_like(scan[..., :1]) * self.scan_cfg.drift_std
            scan = scan.clamp(lo, hi)
        return scan

    def mirror_scan(self, scan: torch.Tensor) -> torch.Tensor:
        """Sagittal left-right flip of a flattened ``(Nx, Ny)`` heading-frame height scan."""
        nx, ny = self.scan_shape
        return scan.unflatten(-1, (nx, ny)).flip(-1).flatten(-2)

    def obs(self, S, a_prev: torch.Tensor, xi: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
        """Noise-free proprioceptive observation + 3D velocity command."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]
        return torch.cat((q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, cmd), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        if not self.obs_cfg.enable_corruption:
            return o
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    def disc_frame(self, S) -> torch.Tensor:
        """Differentiable single-frame AMP discriminator features (v_b, w_b, g_b, q, qd, key_body_pos_b)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        v_b = mv3(Rt, v)
        w_b = mv3(Rt, w)
        g_b = -R[..., 2, :]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        key_p = bp[..., self.key_tracked_idx, :]
        key_b = mv3(Rt.unsqueeze(-3), key_p - p.unsqueeze(-2)).flatten(-2)
        return torch.cat((v_b, w_b, g_b, q, qd, key_b), -1)

    def reward_terms(
        self,
        S,
        cmd: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        foot_forces: torch.Tensor | None = None,
        total_weight: float = 300.0,
    ) -> dict[str, torch.Tensor]:
        """Compute each active weighted locomotion reward term (per-second units)."""
        return compute_reward_terms(
            S,
            cmd,
            a,
            a_prev,
            self._active_rewards,
            default_q=self.default_q,
            stand_joint_w=self.stand_joint_w,
            soft_lo=self.soft_lo,
            soft_hi=self.soft_hi,
            kin=self.kin,
            feet_idx=self.feet,
            foot_forces=foot_forces,
            total_weight=total_weight,
            heightfield=self.heightfield,
        )

    def reward(
        self,
        S,
        cmd: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        foot_forces: torch.Tensor | None = None,
        total_weight: float = 300.0,
    ) -> torch.Tensor:
        """Differentiable total per-step locomotion task reward (scaled by CONTROL_DT)."""
        terms = self.reward_terms(S, cmd, a, a_prev, foot_forces=foot_forces, total_weight=total_weight)
        if not terms:
            return torch.zeros_like(S[0][..., 0])
        return sum(terms.values()) * CONTROL_DT

    def _ground_z(self, S) -> torch.Tensor | None:
        return self.heightfield.query_height(S[0][..., :2]) if self.heightfield is not None else None

    def termination(self, S) -> torch.Tensor:
        return eval_termination(S, self._active_terms, ground_z=self._ground_z(S))

    def soft_termination(self, S) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        return eval_soft_termination(S, self._active_terms, ground_z=self._ground_z(S))

    def critic_features(self, S, cmd: torch.Tensor, xi_n: torch.Tensor) -> torch.Tensor:
        """Privileged critic state features: invariant state, velocity command, standing flag, sim context, and optional terrain."""
        still = is_standing_cmd(cmd, self.standing_threshold).float().unsqueeze(-1)
        if self.heightfield is None:
            base = torch.cat((invariant_features(S), cmd, still, xi_n), -1)
        else:
            p, R, v, w, q, qd = S
            base_h, base_slope = self.heightfield.query_height_and_slope(p[..., :2])
            # Rotate world XY slope into heading frame
            Ht = yaw_mat(R).transpose(-1, -2)
            slope_3 = torch.cat((base_slope, torch.zeros_like(base_h).unsqueeze(-1)), dim=-1)
            slope_h = mv3(Ht, slope_3)[..., :2]
            bp = self.kin.forward(p, R, v, w, q, qd)[0]
            fp = bp[..., self.feet, :]
            foot_clr = fp[..., 2] - self.heightfield.query_height(fp[..., :2])
            base = torch.cat((invariant_features(S, ground_z=base_h), cmd, still, xi_n, slope_h, foot_clr), -1)
        if self.scan_dim > 0:
            scan = self.height_scan(S, noisy=False)
            return torch.cat((base, scan), -1)
        return base
