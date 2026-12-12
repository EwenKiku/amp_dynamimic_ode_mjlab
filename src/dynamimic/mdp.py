"""Differentiable MDP for velocity-conditioned AMP humanoid locomotion."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

from .kinematics import Kinematics
from .motion import CONTROL_DT
from .robot import RobotSpec, SensingCfg
from .rotations import mv3, yaw_mat

MAX_STEP_REWARD = 8.5 * CONTROL_DT  # approx upper bound for normalized logging


def state_dim(num_j: int) -> int:
    return 3 + 9 + 3 + 3 + num_j + num_j


def obs_dim(num_j: int) -> int:
    """[q - default_q - dq0 (J), qd (J), w_b (3), g_b (3), a_prev (J), cmd (3)]."""
    return 3 * num_j + 9


def inv_dim(num_j: int) -> int:
    return 10 + 2 * num_j


def obs_noise(s: SensingCfg, num_j: int) -> torch.Tensor:
    return torch.tensor(
        [s.noise_joint_pos] * num_j
        + [s.noise_joint_vel] * num_j
        + [s.noise_ang_vel] * 3
        + [s.noise_gravity] * 3
        + [0.0] * num_j
        + [0.0] * 3,
        dtype=torch.float32,
    )


@dataclass
class RewardCfg:
    # Velocity tracking (narrow + wide Gaussian kernels + smooth L1 pull for high-speed commands)
    w_lin_vel: float = 3.0
    lin_vel_std: float = 0.5
    w_lin_vel_wide: float = 1.5
    lin_vel_wide_std: float = 1.5
    w_lin_vel_l1: float = -0.5
    w_ang_vel: float = 3.0
    ang_vel_std: float = 0.3
    w_alive: float = 1.0

    # Standing still decoupling
    standing_threshold: float = 0.05
    w_cmd_still: float = -1.5
    w_stand_pose: float = -1.5

    # Stability & smoothness regularization
    w_lin_vel_z: float = -0.1
    w_ang_vel_xy: float = -0.1
    w_flat_ori: float = -1.0
    w_joint_vel: float = -2e-4
    w_action_rate: float = -0.05
    w_joint_limit: float = -10.0
    soft_limit_factor: float = 0.9

    # Differentiable foot contact rewards (driven by DynaMimic predicted contact wrenches)
    w_feet_slide: float = -0.3
    w_feet_stumble: float = -2.0
    w_landing_vel: float = -0.5
    w_single_support: float = 0.5
    contact_force_threshold: float = 10.0
    stumble_ratio: float = 5.0

    # Termination bounds (matching amp_ppo_mjlab: height < 0.35 m or tilt > 60 deg)
    min_height: float = 0.35
    max_tilt_cos: float = math.cos(math.radians(60.0))  # 0.5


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


def invariant_features(S) -> torch.Tensor:
    """Heading-invariant robot state (height, gravity, body linear/angular velocities, joint pos/vel)."""
    p, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    return torch.cat((p[..., 2:3], -R[..., 2, :], mv3(Rt, v), mv3(Rt, w), q, qd), -1)


def is_standing_cmd(cmd: torch.Tensor, threshold: float = 0.05) -> torch.Tensor:
    return (cmd[..., :2].norm(dim=-1) < threshold) & (cmd[..., 2].abs() < threshold)


class MDP:
    def __init__(
        self,
        kin: Kinematics,
        robot: RobotSpec,
        default_q: torch.Tensor,
        xi_dim: int,
        sensing: SensingCfg = SensingCfg(),
        cfg: RewardCfg = RewardCfg(),
    ):
        self.kin = kin
        self.robot = robot
        self.cfg = cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.obs_dim = obs_dim(J)
        self.xi_dim = xi_dim
        self.critic_dim = inv_dim(J) + 4 + xi_dim
        self.obs_noise = obs_noise(sensing, J).to(dev)

        tracked_names = [kin.body_names[i] for i in kin.tracked_idx]
        self.feet = [tracked_names.index(b) for b in robot.foot_bodies if b in tracked_names]
        assert len(self.feet) == 2, f"Expected 2 foot_bodies in tracked_bodies, got {robot.foot_bodies}"

        key_bodies = robot.key_bodies or (robot.foot_bodies + robot.wrist_bodies)
        self.key_tracked_idx = [tracked_names.index(b) for b in key_bodies]

        # Per-joint weights for stand_still_posture (arms 0.5x, hip_roll 3.0x, others 1.0x)
        stand_w = []
        for name in robot.joint_names:
            if re.fullmatch(r".*_(shoulder_.*|elbow|wrist)_joint", name):
                stand_w.append(0.5)
            elif re.fullmatch(r".*_hip_roll_joint", name):
                stand_w.append(3.0)
            else:
                stand_w.append(1.0)
        self.stand_joint_w = torch.tensor(stand_w, dtype=torch.float32, device=dev)

    def obs(self, S, a_prev: torch.Tensor, xi: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
        """Noise-free proprioceptive observation + 3D velocity command."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]
        return torch.cat((q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, cmd), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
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

    def reward(
        self,
        S,
        cmd: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        foot_forces: torch.Tensor | None = None,
        total_weight: float = 300.0,
    ) -> torch.Tensor:
        """Differentiable per-step locomotion task reward (scaled by CONTROL_DT).

        ``foot_forces`` has shape ``(..., 2, 3)`` in world coordinates (Newtons) for (left_foot, right_foot).
        """
        c = self.cfg
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        Ht = yaw_mat(R).transpose(-1, -2)
        v_yaw = mv3(Ht, v)
        w_b = mv3(Rt, w)
        g_b = -R[..., 2, :]

        # 1. Velocity tracking (narrow + wide Gaussian + smooth L1 pull on xy linear, world z angular)
        e_lin = ((v_yaw[..., :2] - cmd[..., :2]) ** 2).sum(-1)
        e_ang = (w[..., 2] - cmd[..., 2]) ** 2
        r = (
            c.w_lin_vel * torch.exp(-e_lin / (c.lin_vel_std**2))
            + c.w_lin_vel_wide * torch.exp(-e_lin / (c.lin_vel_wide_std**2))
            + c.w_lin_vel_l1 * torch.sqrt(e_lin + 1e-2)
            + c.w_ang_vel * torch.exp(-e_ang / (c.ang_vel_std**2))
            + c.w_alive
        )

        # 2. Standing still decoupling (smoothly masked by command)
        m_still = is_standing_cmd(cmd, c.standing_threshold).float()
        r_still = (v_yaw[..., :2] ** 2).sum(-1) + 0.5 * (w[..., 2] ** 2)
        # Smooth L1 on joint deviation for clean gradients near default_q
        dq = q - self.default_q
        r_pose = (self.stand_joint_w * (torch.sqrt(dq * dq + 1e-4) - 1e-2)).sum(-1)
        r = r + m_still * (c.w_cmd_still * r_still + c.w_stand_pose * r_pose)

        # 3. Orientation, velocity & smoothness regularization
        r = (
            r
            + c.w_lin_vel_z * (v[..., 2] ** 2)
            + c.w_ang_vel_xy * (w_b[..., 0] ** 2 + w_b[..., 1] ** 2)
            + c.w_flat_ori * (g_b[..., 0] ** 2 + g_b[..., 1] ** 2)
            + c.w_joint_vel * (qd**2).sum(-1)
            + c.w_action_rate * ((a - a_prev) ** 2).sum(-1)
            + c.w_joint_limit * (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        )

        # 4. Differentiable foot contact rewards using DynaMimic predicted contact forces + FK
        if foot_forces is not None:
            _, _, bv, _ = self.kin.forward(p, R, v, w, q, qd)
            fv = bv[..., self.feet, :]  # (..., 2, 3)
            fz = foot_forces[..., 2]  # (..., 2)
            fxy = torch.sqrt((foot_forces[..., :2] ** 2).sum(-1) + 1e-6)  # (..., 2)
            c_foot = torch.sigmoid((fz - c.contact_force_threshold) / 5.0)

            # Feet slide penalty: horizontal foot speed while in contact
            slip = torch.sqrt((fv[..., :2] ** 2).sum(-1) + 1e-6)
            r = r + c.w_feet_slide * (c_foot * slip).sum(-1)

            # Feet stumble penalty: excessive horizontal force relative to normal force
            stumble = torch.relu(fxy - c.stumble_ratio * fz.clamp_min(0.0)) / max(total_weight, 1.0)
            r = r + c.w_feet_stumble * stumble.sum(-1)

            # Landing impact penalty: downward foot speed while in contact
            land_vz = torch.relu(-fv[..., 2]) ** 2
            r = r + c.w_landing_vel * (c_foot * land_vz).sum(-1)

            # Gentle single-support encouragement when moving (prevents double-support shuffling)
            if c.w_single_support > 0:
                single_sup = (c_foot[..., 0] - c_foot[..., 1]) ** 2
                r = r + (1.0 - m_still) * c.w_single_support * single_sup

        return r * CONTROL_DT

    def termination(self, S) -> torch.Tensor:
        p, R = S[0], S[1]
        return (p[..., 2] < self.cfg.min_height) | (R[..., 2, 2] < self.cfg.max_tilt_cos)

    def soft_termination(self, S, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        alive_z = torch.sigmoid((p[..., 2] - self.cfg.min_height) / tz)
        alive_t = torch.sigmoid((R[..., 2, 2] - self.cfg.max_tilt_cos) / tt)
        return 1.0 - alive_z * alive_t

    def critic_features(self, S, cmd: torch.Tensor, xi_n: torch.Tensor) -> torch.Tensor:
        """Privileged critic state features: invariant state, velocity command, standing flag, and sim context."""
        still = is_standing_cmd(cmd, self.cfg.standing_threshold).float().unsqueeze(-1)
        return torch.cat((invariant_features(S), cmd, still, xi_n), -1)
