"""DynaMimic + AMP Locomotion training & evaluation runner.

Physics-informed differentiable world model (contact wrench prediction + Lagrangian
forward dynamics), ODE Policy action-dynamics head, 32-step SHAC BPTT with differentiable
AMP style rewards (spectral-norm LSGAN + R1 GP + 70/30 velocity-matched sampling + sagittal
mirroring), SIL + EMA, MuonAdam + FlatAdam, value-gradient consistency (v_gcons), and CUDA graphs.
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import mujoco
import torch
import torch.nn as nn

from . import networks, rotations
from .amp import AMPDiscriminator, AMPMotionDataset, DiscMirror
from .buffer import ReplayBuffer
from .dr import XiLayout
from .dynamics import RigidBodyDynamics, discover_support_bodies
from .env import CommandCfg, LocomotionSim, make_sim
from .kinematics import Kinematics
from .mdp import (
    MAX_STEP_REWARD,
    MDP,
    RewardCfg,
    flatten_state,
    is_standing_cmd,
    obs_dim,
    unflatten_state,
)
from .mirror import Mirror
from .motion import CONTROL_DT
from .networks import Critic, DynaMimicWorldModel, Policy
from .objective import actor_objective
from .optim import FlatAdam, MuonAdam
from .robot import RobotSpec, get_robot
from .rotations import mv3, yaw_mat

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class TrainCfg:
    robot: str = "rp1"
    motion_dir: str | None = None
    log_dir: str = os.path.join(REPO_ROOT, "logs", "rp1_amp_dynamimic")
    seed: int = 0
    resume: str | None = None
    init: str | None = None
    iterations: int = 8000
    ckpt_every: int = 1000
    log_every: int = 50

    # Simulator, replay, and imagination
    num_envs: int = 4096
    buffer_steps: int = 600
    utd: float = 0.4
    warmup_steps: int = 64
    horizon: int = 32
    hist: int = 5
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.0
    amp: str = "bf16"
    max_episode_steps: int = 1000
    rsi_prob: float = 0.3

    # Velocity command ranges (matching amp_ppo_mjlab RP1-AMP-Flat)
    lin_vel_x_min: float = -0.6
    lin_vel_x_max: float = 2.5
    lin_vel_y_max: float = 0.6
    ang_vel_z_max: float = 1.5
    rel_standing_envs: float = 0.2

    # AMP discriminator & differentiable style reward
    task_style_lerp: float = 0.7
    style_reward_scale: float = 15.0
    amp_grad_scale: float = 0.5  # 0.0 = Critic/SIL only; (0, 1] = differentiable style BPTT
    disc_steps: int = 5
    disc_stride: int = 3
    disc_hidden: str = "1024,512,256"
    disc_lr: float = 5e-5
    disc_gp: float = 10.0
    disc_batches: int = 1
    disc_batch: int = 1024
    disc_spectral_norm: bool = True
    disc_mirror: bool = True
    velocity_uniform_ratio: float = 0.3

    # World model (DynaMimic physics-informed)
    wm_wrench_weight: float = 1.0
    wm_res_weight: float = 1e-3
    wm_hidden: str = "1024,1024,1024"
    wm_mirror: float = 0.5
    wm_window: int = 8
    wm_batches: int = 5
    wm_batch: int = 2048

    # Policy (joint interface; ODE action dynamics)
    ode_delta_bound: float = 1.62
    ode_action_margin: float = 4.0
    dec_hidden: str = "512,256,128"
    critic_hidden: str = "512,256,128"
    pi_batch: int = 2048
    muon_wd: float = 0.1
    pi_muon_io: bool = True
    pi_beta1: float = 0.9
    pi_clip_value: float = 0.1
    pi_ema: float = 0.995
    pi_sym: float = 1.0  # sagittal mirror symmetry loss weight on policy actions (0 = off)
    sil: float = 1.0
    sil_wmax: float = 5.0

    # Critic + Value-Gradient Consistency
    critic_epochs: int = 5
    critic_minibatches: int = 4
    v_gcons: float = 0.5
    v_gcons_n: int = 4096
    v_gcons_epochs: int = 1

    # Long-run stability guards
    v_clip: float = 10.0
    v_clip_raw: bool = True
    wm_guard: float = 5.0
    v_guard: float = 5.0

    # Learning rate schedule (WSD: warmup -> stable flat -> cosine decay)
    lr: float = 4e-4
    lr_decay_iters: int = 0
    lr_stable_frac: float = 0.7
    lr_min_ratio: float = 0.05
    pi_warmup: int = 50
    pi_lr_mult: float = 2.0

    def __post_init__(self) -> None:
        assert not (self.resume and self.init), "Specify at most one of resume or init"
        assert self.ode_delta_bound >= 0, "ode_delta_bound must be >= 0"
        assert self.ode_action_margin >= 0, "ode_action_margin must be >= 0"
        assert 0.0 <= self.task_style_lerp <= 1.0, "task_style_lerp must be in [0, 1]"
        assert 0.0 <= self.amp_grad_scale <= 1.0, "amp_grad_scale must be in [0, 1]"
        assert 0.0 <= self.lr_stable_frac < 1.0, "lr_stable_frac must be in [0, 1)"
        assert 0.0 < self.lr_min_ratio <= 1.0, "lr_min_ratio must be in (0, 1]"
        assert self.pi_warmup >= 0, "pi_warmup must be >= 0"
        assert self.v_gcons >= 0, "v_gcons must be >= 0"
        self.v_clip_raw = self.v_clip_raw and self.v_clip > 0


def _widths(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(","))


def _rot_vee(M: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) -> (..., 3): axial vector of M - M^T (tangent to SO(3))."""
    return torch.stack((M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]), -1)


def _save_atomic(obj: dict, path: str) -> None:
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _ode_action_bounds(kin: Kinematics, robot: RobotSpec, margin: float, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-joint action limits: [(q_lo - q0) / alpha - margin, (q_hi - q0) / alpha + margin] clamped to [-20, 20]."""
    q0 = torch.tensor(robot.default_joint_pos_list(), dtype=torch.float32, device=device)
    alpha = torch.tensor(robot.action_scale_list(), dtype=torch.float32, device=device)
    act_lo = ((kin.q_lo - q0) / alpha - margin).clamp(min=-20.0)
    act_hi = ((kin.q_hi - q0) / alpha + margin).clamp(max=20.0)
    return act_lo, act_hi


def build_policy_from_ckpt(ck: dict, robot: RobotSpec, device: str) -> tuple[Policy, int]:
    """Rebuild and load an ODE locomotion Policy from a checkpoint dict; returns ``(pi, hist)``."""
    a = ck["args"]
    Hh = int(a.get("hist", 5))
    J = robot.num_joints
    networks.AMP_DTYPE = torch.bfloat16 if a.get("amp", "none") == "bf16" else None
    pi = Policy(
        obs_dim(J),
        J,
        hist=Hh,
        dec_hidden=_widths(a.get("dec_hidden", "512,256,128")),
        ode_delta_bound=a.get("ode_delta_bound", 1.62),
    ).to(device)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    return pi, Hh


class Graphed:
    """Warm up ``fn`` on a side stream, capture into a CUDA graph, and replay thereafter."""

    def __init__(self, fn, ready, warmup: int = 3, pool=None):
        self.fn, self.ready, self.warmup, self.pool = fn, ready, warmup, pool
        self.calls, self.graph, self.out, self.stream = 0, None, None, None

    def __call__(self):
        if self.graph is None and not self.ready():
            out = self.fn()
            torch.cuda.empty_cache()
            return out
        self.calls += 1
        if self.stream is None:
            self.stream = torch.cuda.Stream()
        if self.calls <= self.warmup:
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                out = self.fn()
            torch.cuda.current_stream().wait_stream(self.stream)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            t0 = time.time()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, pool=self.pool, stream=self.stream):
                self.out = self.fn()
            torch.cuda.synchronize()
            print(
                f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved",
                flush=True,
            )
        self.graph.replay()
        return tuple(x.clone() for x in self.out)


class DynaMimicRunner:
    """Runner for training and evaluating DynaMimic + Differentiable AMP humanoid locomotion."""

    def __init__(self, cfg: TrainCfg, device: str = "cuda:0"):
        self.cfg = cfg
        self.dev = device

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(cfg.seed)
        networks.AMP_DTYPE = torch.bfloat16 if cfg.amp == "bf16" else None
        networks.RunningNorm.no_sync = True
        rotations.ELEMENTWISE = True

        os.makedirs(cfg.log_dir, exist_ok=True)
        with open(os.path.join(cfg.log_dir, "args.json"), "w") as fp:
            json.dump(asdict(cfg), fp, indent=2)

        self.Hh, self.HZ = cfg.hist, cfg.horizon
        self.disc_steps, self.disc_stride = cfg.disc_steps, cfg.disc_stride
        self.disc_hist = (self.disc_steps - 1) * self.disc_stride + 1
        # Indices into concatenated [disc_pre (disc_hist - 1), disc_imag (HZ)] -> (HZ, disc_steps)
        t_idx = torch.arange(self.HZ, device=device).unsqueeze(1)
        s_off = torch.arange(0, self.disc_hist, self.disc_stride, device=device).unsqueeze(0)
        self._disc_win_idx = t_idx + s_off  # (HZ, disc_steps)

        robot = get_robot(cfg.robot)
        self.robot = robot
        self.act_lag = robot.dr.act_lag
        self.J = robot.num_joints
        self.kin = Kinematics(robot, device)
        self.layout = XiLayout(robot, device)

        self.amp_data = AMPMotionDataset(
            cfg.motion_dir or robot.motion_dir,
            robot,
            self.kin,
            device,
            disc_obs_steps=self.disc_steps,
            disc_obs_stride=self.disc_stride,
            uniform_ratio=cfg.velocity_uniform_ratio,
        )
        self.disc_mirror = DiscMirror(robot, self.amp_data.key_bodies, device) if cfg.disc_mirror else None

        self.mdp = MDP(
            self.kin,
            robot,
            torch.tensor(robot.default_joint_pos_list(), device=device),
            self.layout.dim,
            robot.sensing,
            RewardCfg(),
        )

        support_bodies, _ = discover_support_bodies(
            mujoco.MjModel.from_xml_path(robot.mjcf_path), self.kin.movable_body_names
        )
        assert all(b in support_bodies for b in robot.foot_bodies), (
            f"foot_bodies {robot.foot_bodies} must be in discovered support_bodies {support_bodies}"
        )
        self._foot_support_idx = [support_bodies.index(b) for b in robot.foot_bodies]

        cmd_cfg = CommandCfg(
            lin_vel_x=(cfg.lin_vel_x_min, cfg.lin_vel_x_max),
            lin_vel_y=(-cfg.lin_vel_y_max, cfg.lin_vel_y_max),
            ang_vel_z=(-cfg.ang_vel_z_max, cfg.ang_vel_z_max),
            rel_standing_envs=cfg.rel_standing_envs,
        )
        self.env = LocomotionSim(
            make_sim(robot),
            cfg.num_envs,
            robot,
            self.mdp,
            device,
            amp_data=self.amp_data,
            cmd_cfg=cmd_cfg,
            gamma=cfg.gamma,
            max_episode_steps=cfg.max_episode_steps,
            rsi_prob=cfg.rsi_prob,
            support_bodies=support_bodies,
            wrench_moment_scale=DynaMimicWorldModel.WRENCH_MOMENT_SCALE,
        )
        self.env.set_act_lag(*self.act_lag)

        self.dyn = RigidBodyDynamics(
            robot,
            self.env.sim.mj_model,
            device,
            self.layout.slices,
            support_bodies=support_bodies,
            link_bodies=self.layout.link_bodies,
        )
        self.wm = DynaMimicWorldModel(
            self.dyn,
            self.layout.dim,
            use_prev_action=self.act_lag[1] > 0,
            hidden=_widths(cfg.wm_hidden),
            dt=CONTROL_DT,
        ).to(device)
        act_lo, act_hi = _ode_action_bounds(self.kin, robot, cfg.ode_action_margin, device)
        self.pi = Policy(
            self.mdp.obs_dim,
            self.J,
            hist=self.Hh,
            dec_hidden=_widths(cfg.dec_hidden),
            ode_delta_bound=cfg.ode_delta_bound,
            act_lo=act_lo,
            act_hi=act_hi,
        ).to(device)
        self.critic = Critic(self.mdp.critic_dim, hidden=_widths(cfg.critic_hidden)).to(device)
        self.disc = AMPDiscriminator(
            self.amp_data.disc_dim,
            num_steps=self.disc_steps,
            hidden=_widths(cfg.disc_hidden),
            style_reward_scale=cfg.style_reward_scale,
            use_spectral_norm=cfg.disc_spectral_norm,
        ).to(device)

        self.opt_wm = MuonAdam(self.wm, [self.wm.net], lr=cfg.lr, betas=(0.9, 0.999), flat_adam=True, weight_decay=cfg.muon_wd)
        self.opt_pi = MuonAdam(
            self.pi, [self.pi.dec], lr=cfg.lr, betas=(cfg.pi_beta1, 0.95), io=cfg.pi_muon_io, weight_decay=cfg.muon_wd
        )
        self.opt_v = FlatAdam(self.critic.parameters(), cfg.lr)
        self.opt_disc = torch.optim.AdamW(
            [
                {"params": list(self.disc.trunk.parameters()), "weight_decay": 1e-3, "lr": torch.tensor(float(cfg.disc_lr), device=device)},
                {"params": list(self.disc.head.parameters()), "weight_decay": 1e-1, "lr": torch.tensor(float(cfg.disc_lr), device=device)},
            ],
            betas=(0.9, 0.999),
            fused=True,
            capturable=True,
        )

        self.pi_avg = (
            torch.optim.swa_utils.AveragedModel(
                self.pi, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.pi_ema), use_buffers=True
            )
            if cfg.pi_ema > 0
            else None
        )

        self.nonfinite = torch.zeros((), dtype=torch.long, device=device)
        self.sil_diag = torch.zeros(2, device=device)
        self.gc_diag = torch.zeros(2, device=device)
        self.wm_diag = torch.zeros(3, device=device)  # [l_state, l_wrench, l_res]
        self.disc_diag = torch.zeros(4, device=device)  # [loss, gp, pol_score, demo_score]
        self.wm_ema, self.wm_skip = torch.zeros((), device=device), torch.zeros((), device=device)
        self.v_ema, self.v_skip = torch.zeros((), device=device), torch.zeros((), device=device)
        self.v_sat = torch.zeros((), device=device)
        self.alpha = torch.tensor(robot.action_scale_list(), device=device)
        self.err_floor = torch.cat(
            (
                torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                torch.full((self.J,), 3e-3), torch.full((self.J,), 5e-2),
            )
        ).to(device)

        self.start_it, self.wall_offset, self.sim_steps = 0, 0.0, 0

        if cfg.resume:
            ck = torch.load(cfg.resume, map_location=device, weights_only=False)
            assert "opt_pi" in ck, f"resume {cfg.resume}: missing optimizer state (use last.pt)"
            self.wm.load_state_dict(ck["wm"])
            self.pi.load_state_dict(ck.get("pi_live", ck["pi"]))
            self.critic.load_state_dict(ck["critic"])
            if "disc" in ck:
                self.disc.load_state_dict(ck["disc"])
            self.opt_wm.load_state_dict(ck["opt_wm"])
            self.opt_pi.load_state_dict(ck["opt_pi"])
            self.opt_v.load_state_dict(ck["opt_v"])
            if "opt_disc" in ck:
                self.opt_disc.load_state_dict(ck["opt_disc"])
            self.start_it, self.wall_offset, self.sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
            if self.pi_avg is not None and ck.get("pi_avg") is not None:
                self.pi_avg.load_state_dict(ck["pi_avg"])
            del ck
        elif cfg.init:
            ck = torch.load(cfg.init, map_location=device, weights_only=False)
            if "wm" in ck:
                self.wm.load_state_dict(ck["wm"])
            if "pi" in ck:
                self.pi.load_state_dict(ck.get("pi_live", ck["pi"]))
            if "critic" in ck:
                self.critic.load_state_dict(ck["critic"])
            if "disc" in ck:
                self.disc.load_state_dict(ck["disc"])
            if self.pi_avg is not None and "pi" in ck:
                self.pi_avg.module.load_state_dict(ck["pi"])
                self.pi_avg.n_averaged.fill_(1)
            print(f"init: loaded weights from {cfg.init} (it {ck.get('iteration', '?')})", flush=True)
            del ck

        self._pi_avg_n: int = int(self.pi_avg.n_averaged) if self.pi_avg is not None else 0

        self.mirror = (
            Mirror(
                robot,
                self.layout.slices,
                device,
                support_names=support_bodies,
                link_bodies=self.layout.link_bodies,
            )
            if (cfg.wm_mirror > 0 or cfg.pi_sym > 0)
            else None
        )

        # Compile hot MDP / rollout kernels
        self.mdp.reward = torch.compile(self.mdp.reward)
        self.mdp.termination = torch.compile(self.mdp.termination)
        self.mdp.obs = torch.compile(self.mdp.obs)
        self.mdp.disc_frame = torch.compile(self.mdp.disc_frame)
        self.wm_rollout = torch.compile(self._wm_rollout)
        self.imag_step = torch.compile(self._imag_step)
        self.wm_norm_data_c = torch.compile(self._wm_norm_data)
        self.wm_err = torch.compile(self._wm_err)
        self.reward_term = torch.compile(self._reward_term)
        self.critic_input_c = torch.compile(self._critic_input)
        self.gae_targets_c = torch.compile(self._gae_targets)
        self.critic_loss_c = torch.compile(self._critic_loss)

        self.buffer = ReplayBuffer(
            cfg.buffer_steps, cfg.num_envs, device, self.J, self.layout.dim,
            num_support=len(support_bodies),
            disc_dim=self.amp_data.disc_dim,
        )
        self.obs_hist = torch.zeros(cfg.num_envs, self.Hh, self.mdp.obs_dim, device=device)
        self._cg: dict = {"calls": 0}

    # ---------------- Compiled sub-kernels ----------------
    def _wm_rollout(self, s, a, a_prev, xi):
        S = unflatten_state(s[:, 0])
        preds, ws, taus = [], [], []
        for j in range(self.cfg.wm_window):
            xj = xi[:, j]
            S, Wj, tj = self.wm.step_with_forces(S, a[:, j], a_prev[:, j], xj, self.layout.normalize(xj))
            preds.append(S), ws.append(Wj), taus.append(tj)
        S_seq = tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))
        return S_seq, torch.stack(ws, 1), torch.stack(taus, 1)

    def _wm_err(self, S_hat, W_hat, tau_res, s1, w_star, mask):
        std = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
        e_state = ((self.wm.state_error(S_hat, unflatten_state(s1)) / std) ** 2).mean(-1)
        denom = mask.sum().clamp(min=1)
        l_state = (e_state * mask).sum() / denom
        l_wrench = (self.wm.wrench_loss(W_hat, w_star) * mask).sum() / denom
        l_res = (self.wm.residual_loss(tau_res) * mask).sum() / denom
        loss = l_state + self.cfg.wm_wrench_weight * l_wrench + self.cfg.wm_res_weight * l_res
        return loss, e_state[:, -1], l_state.detach(), l_wrench.detach(), l_res.detach()

    def _imag_step(self, S, o_hist, a_prev, cmd, xi, xi_n):
        a = self.pi(o_hist, a_prev=a_prev)
        S1, W_world, _ = self.wm.step_with_forces(S, a, a_prev, xi, xi_n)
        foot_f = W_world[:, :, self._foot_support_idx, :3].mean(dim=1)  # (B, 2, 3) Newtons
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, cmd))
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return S1, a, o_hist, foot_f

    def _style_reward(self, disc_seq: torch.Tensor, grad_scale: float) -> torch.Tensor:
        """Compute strided-window AMP style rewards from ``disc_seq (disc_hist - 1 + H, B, D)``."""
        if grad_scale > 0:
            disc_win = disc_seq[self._disc_win_idx].permute(0, 2, 1, 3)
            return self.disc.style_reward(disc_win, dt=CONTROL_DT, grad_scale=grad_scale)[0]
        chunks = [
            self.disc.style_reward(
                disc_seq[self._disc_win_idx[t0 : t0 + 8]].permute(0, 2, 1, 3),
                dt=CONTROL_DT,
                grad_scale=0.0,
            )[0]
            for t0 in range(0, self.HZ, 8)
        ]
        return torch.cat(chunks, dim=0)

    def _reward_term(self, S_all, cmd_all, A_flat, Ap_flat, foot_f_flat):
        r_task = self.mdp.reward(S_all, cmd_all, A_flat, Ap_flat, foot_forces=foot_f_flat, total_weight=self.dyn.weight)
        return r_task, self.mdp.soft_termination(S_all)

    def _gae_targets(self, V, rews, dones):
        H = rews.shape[0]
        adv = torch.zeros_like(V[0])
        out = [None] * H
        for t in range(H - 1, -1, -1):
            c = 1.0 - dones[t]
            adv = rews[t] + self.cfg.gamma * c * V[t + 1] - V[t] + self.cfg.gamma * self.cfg.lam * c * adv
            out[t] = adv + V[t]
        return torch.stack(out)

    def _clip_v(self, v):
        return self.cfg.v_clip * torch.tanh(v / self.cfg.v_clip) if self.cfg.v_clip > 0 else v

    def _V(self, x):
        return self._clip_v(self.critic(x))

    def _critic_loss(self, x, y):
        v = self.critic(x)
        return ((v if self.cfg.v_clip_raw else self._clip_v(v)) - y).pow(2).mean()

    def _wm_norm_data(self, s, s1, a, a_prev, xi):
        S, S1 = unflatten_state(s), unflatten_state(s1)
        return self.wm.inputs(S, a, a_prev, self.layout.normalize(xi)), self.wm.increments(S, S1)

    def _critic_input(self, S, cmd, xi_n):
        return self.mdp.critic_features(S, cmd, xi_n)

    def _lr_at(self, it: int) -> float:
        cfg = self.cfg
        total = cfg.lr_decay_iters or cfg.iterations
        stable_end = int(total * cfg.lr_stable_frac)
        if it < stable_end:
            return cfg.lr
        progress = min(1.0, (it - stable_end) / max(total - stable_end, 1))
        return cfg.lr * (cfg.lr_min_ratio + 0.5 * (1.0 - cfg.lr_min_ratio) * (1.0 + math.cos(math.pi * progress)))

    def _pi_mult_at(self, it: int) -> float:
        cfg = self.cfg
        if cfg.pi_warmup > 0 and it < cfg.pi_warmup:
            return cfg.pi_lr_mult * (it + 1) / cfg.pi_warmup
        return cfg.pi_lr_mult

    @staticmethod
    def _set_requires_grad(m: nn.Module, flag: bool) -> None:
        for p in m.parameters():
            p.requires_grad_(flag)

    def _mirror_windows(self, w: dict, n: int) -> dict:
        out = dict(w)
        ms = lambda x: flatten_state(self.mirror.state(unflatten_state(x)))  # noqa: E731
        pairs = [
            ("s", ms), ("s1", ms), ("a", self.mirror.joints), ("a_prev", self.mirror.joints),
            ("xi", self.mirror.xi), ("w", self.mirror.wrenches),
        ]
        for k, fn in pairs:
            out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
        return out

    # ---------------- World model update ----------------
    def wm_update(self):
        cfg = self.cfg
        w = self.buffer.sample_windows(cfg.wm_batch, cfg.wm_window)
        if self.mirror is not None:
            w = self._mirror_windows(w, int(cfg.wm_batch * cfg.wm_mirror))
        S_hat, W_hat, tau_res = self.wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
        loss, e_last, l_state, l_wrench, l_res = self.wm_err(S_hat, W_hat, tau_res, w["s1"], w["w"], w["mask"])
        self.wm_diag[0].copy_(l_state)
        self.wm_diag[1].copy_(l_wrench)
        self.wm_diag[2].copy_(l_res)
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        if cfg.wm_guard > 0:
            l = loss.detach()
            ok = torch.isfinite(l) & torch.isfinite(gn) & ((self.wm_ema <= 0) | (l < cfg.wm_guard * self.wm_ema))
            self.wm_skip.add_((~ok).float())
            self.wm_ema.copy_(torch.where(ok, torch.where(self.wm_ema > 0, 0.99 * self.wm_ema + 0.01 * l, l), self.wm_ema))
            for p in self.wm.parameters():
                if p.grad is not None:
                    p.grad.copy_(torch.where(ok, p.grad, 0.0))
            self.opt_wm.step(ok=ok)
        else:
            self.opt_wm.step()
        m = w["mask"][:, -1]
        return loss.detach(), (e_last.detach() * m).sum() / m.sum().clamp(min=1)

    # ---------------- AMP Discriminator update (real cached features, CUDA-graph capturable) ----------------
    def disc_update(self):
        cfg = self.cfg
        self.disc.train()
        pol_obs, cmd, valid = self.buffer.sample_disc_windows(cfg.disc_batch, self.disc_steps, self.disc_stride)
        with torch.no_grad():
            demo_obs = self.amp_data.sample_disc_trajectories(cmd)  # (B, S, D)
            if self.disc_mirror is not None:
                pol_obs = torch.cat((pol_obs, self.disc_mirror(pol_obs)), dim=0)
                demo_obs = torch.cat((demo_obs, self.disc_mirror(demo_obs)), dim=0)
                w_valid = torch.cat((valid.float(), valid.float()), dim=0)
            else:
                w_valid = valid.float()

        pol_norm = self.disc.normalize(pol_obs)
        demo_norm = self.disc.normalize(demo_obs)
        pol_score = self.disc.forward_normed(pol_norm)
        demo_score = self.disc.forward_normed(demo_norm)

        denom = w_valid.sum().clamp(min=1.0)
        l_pol = (((pol_score + 1.0) ** 2) * w_valid).sum() / denom
        l_demo = (((demo_score - 1.0) ** 2) * w_valid).sum() / denom
        loss = 0.5 * (l_pol + l_demo)
        gp = self.disc.compute_grad_penalty(demo_norm, scale=cfg.disc_gp)

        self.opt_disc.zero_grad(set_to_none=True)
        (loss + gp).backward()
        nn.utils.clip_grad_norm_(self.disc.parameters(), 1.0)
        self.opt_disc.step()

        # Fit normalizer jointly on real policy & demonstration frames
        self.disc.obs_norm.update(torch.cat((pol_obs, demo_obs), dim=0))

        self.disc_diag[0].copy_(loss.detach())
        self.disc_diag[1].copy_(gp.detach())
        self.disc_diag[2].copy_((pol_score.detach() * w_valid).sum() / denom)
        self.disc_diag[3].copy_((demo_score.detach() * w_valid).sum() / denom)
        return loss.detach(), gp.detach()

    # ---------------- Value-Gradient Consistency ----------------
    @staticmethod
    def _gc_coords(g, R, scale):
        parts = (g[0], _rot_vee(R.transpose(-1, -2) @ g[1]), *g[2:])
        return torch.cat([p.flatten(1) for p in parts], -1) * scale

    def _gc_scale(self, S_c, B):
        xs = [x.view(self.HZ + 1, B, *x.shape[1:]) for x in S_c]
        d = (
            xs[0][1:] - xs[0][:-1],
            0.5 * _rot_vee(xs[1][:-1].transpose(-1, -2) @ xs[1][1:]),
            *(x[1:] - x[:-1] for x in xs[2:]),
        )
        return torch.cat([v.flatten(2) for v in d], -1).flatten(0, 1).std(0).clamp(min=1e-6)

    def _value_grad_targets(
        self,
        Ss,
        r,
        d,
        c_t,
        v_boot,
        S_all,
        cmd_all,
        A_flat,
        Ap_flat,
        foot_f_flat,
        style_skip,
        disc_pre,
        disc_imag_last,
    ):
        H, B = r.shape
        n = (H - 1) * B
        with torch.no_grad():
            G, Gs = v_boot.detach().float(), []
            for t in range(H - 1, 0, -1):
                G = r[t].detach() + self.cfg.gamma * (1 - d[t].detach()) * G
                Gs.append(G)
            Gk = torch.stack(Gs[::-1])
            ct = c_t.detach()
            disc = self.cfg.gamma ** torch.arange(H, device=self.dev, dtype=torch.float32).unsqueeze(-1)
            w_r = (disc * ct)[:-1].flatten()
            w_d = (self.cfg.gamma * disc * ct)[:-1].flatten() * Gk.flatten()
            ck = (disc * ct)[1:]
            task_w = torch.where(style_skip.unsqueeze(0).expand(H - 1, B).flatten(), 1.0, self.cfg.task_style_lerp)
            w_r_full = (disc * ct).flatten()
            style_w_full = torch.where(
                style_skip.unsqueeze(0).expand(H, B).flatten(), 0.0, 1.0 - self.cfg.task_style_lerp
            )
        S_leaf = tuple(x[:n].detach().requires_grad_() for x in S_all)
        rl, dl = self.reward_term(
            S_leaf, cmd_all[:n], A_flat[:n].detach(), Ap_flat[:n].detach(), foot_f_flat[:n].detach()
        )
        loc_obj = (w_r * task_w * rl - w_d * dl).sum()
        # Subtract direct strided-window AMP style gradients w.r.t. S_0..S_{H-2} so targets match dV/dS
        if self.cfg.amp_grad_scale > 0 and self.cfg.task_style_lerp < 1.0:
            disc_l = self.mdp.disc_frame(S_leaf).view(H - 1, B, -1)
            disc_seq_l = torch.cat((disc_pre.detach(), disc_l, disc_imag_last.detach().unsqueeze(0)), dim=0)
            r_style_l = self._style_reward(disc_seq_l, grad_scale=self.cfg.amp_grad_scale)
            loc_obj = loc_obj + (w_r_full * style_w_full * r_style_l.flatten()).sum()
        loc = torch.autograd.grad(loc_obj, S_leaf, allow_unused=True)
        out = []
        for i in range(6):
            cs = torch.stack([Ss[k][i].grad if Ss[k][i].grad is not None else torch.zeros_like(Ss[k][i]) for k in range(H - 1)])
            cs = -B * cs.flatten(0, 1) - (loc[i] if loc[i] is not None else 0)
            out.append(cs / ck.flatten().clamp(min=1e-3).view(-1, *[1] * (cs.dim() - 1)))
        return tuple(out), (ct[1:] > 0.5).float().flatten()

    def _gcons_loss(self, S, cmd, xi_n, T, m, scale):
        S = tuple(x.detach().requires_grad_() for x in S)
        X = self.critic_input_c(S, cmd, xi_n)
        Xl = X.detach().requires_grad_()
        u = torch.autograd.grad(self.critic(Xl).sum(), Xl, create_graph=True)[0]
        gS = torch.autograd.grad(X, S, grad_outputs=u.detach(), allow_unused=True)
        gS = tuple((x if x is not None else torch.zeros_like(s)).detach().requires_grad_() for x, s in zip(gS, S))
        R = S[1].detach()
        zt = self._gc_coords(T, R, scale)
        diff = self._gc_coords(gS, R, scale) - zt
        msum = m.sum().clamp(min=1)
        den = ((m * (zt**2).sum(-1)).sum() / msum).clamp(min=1e-12)
        err = (m * (diff**2).sum(-1)).sum() / msum / den
        e = torch.autograd.grad(err, gS)
        with torch.no_grad():
            eps = 0.05 / self._gc_coords(e, R, 1 / scale).norm(dim=-1).clamp(min=1e-12)
            shift = lambda sg: tuple(x + sg * eps.view(-1, *[1] * (x.dim() - 1)) * ex for x, ex in zip(S, e))  # noqa: E731
            Je = (self.critic_input_c(shift(1), cmd, xi_n) - self.critic_input_c(shift(-1), cmd, xi_n)) / (2 * eps.unsqueeze(-1))
            zg = diff + zt
            cos = (m * (zg * zt).sum(-1) / (zg.norm(dim=-1) * zt.norm(dim=-1)).clamp(min=1e-12)).sum() / msum
        return (u * Je).sum(), err.detach(), cos

    @torch.no_grad()
    def _real_returns(self, s, disc_pre, xi_n):
        """Compute H-step real trajectory returns combining real task reward + cached AMP style reward for SIL."""
        w, ok = self.buffer.forward_from(
            s["age"], s["env"], self.HZ, ("s1", "a", "r", "cmd", "done", "skip_disc", "disc_f1")
        )
        B = ok.shape[0]
        r_task = w["r"]  # (H, B)
        disc_real = w["disc_f1"].float()  # (H, B, D) cached, zero FK!
        disc_seq = torch.cat((disc_pre, disc_real), dim=0)  # (disc_hist - 1 + H, B, D)
        r_style = self._style_reward(disc_seq, grad_scale=0.0)
        skip = w["skip_disc"] | is_standing_cmd(w["cmd"], self.mdp.cfg.standing_threshold)
        r_mix = torch.where(skip, r_task, self.cfg.task_style_lerp * r_task + (1.0 - self.cfg.task_style_lerp) * r_style)

        alive = torch.cumprod(1 - w["done"].float(), 0)
        c_t = torch.cat((torch.ones(1, B, device=self.dev), alive[:-1]), 0)
        disc_pow = self.cfg.gamma ** torch.arange(self.HZ, device=self.dev, dtype=torch.float32).unsqueeze(-1)
        X_end = self.critic_input_c(unflatten_state(w["s1"][-1]), w["cmd"][-1], xi_n)
        G = (disc_pow * c_t * r_mix).sum(0) + self.cfg.gamma**self.HZ * alive[-1] * self._V(X_end)
        return G, ok.float(), w["a"][0]

    @torch.no_grad()
    def _ema_update(self) -> None:
        avg = list(self.pi_avg.module.parameters()) + list(self.pi_avg.module.buffers())
        live = [t.detach() for t in list(self.pi.parameters()) + list(self.pi.buffers())]
        torch._foreach_lerp_(avg, live, 1 - self.cfg.pi_ema)

    def _gated_step(self, gn: torch.Tensor) -> None:
        finite = torch.isfinite(gn)
        self.nonfinite.add_((~finite).long())
        for p in self.pi.parameters():
            if p.grad is not None:
                p.grad.copy_(torch.where(finite, p.grad, 0.0))
        self.opt_pi.step(ok=finite)

    # ---------------- Policy + Critic update ----------------
    def policy_update(self):
        cfg = self.cfg
        B = cfg.pi_batch
        s, h = self.buffer.sample_starts(B, self.Hh, disc_hist=self.disc_hist - 1)
        S0 = S = unflatten_state(s["s"])
        xi, cmd, a_prev = s["xi"], s["cmd"], s["a_prev"]
        xi_n = self.layout.normalize(xi)
        with torch.no_grad():
            o_hist = self.mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["cmd"])
            disc_pre = h["disc_f"].transpose(0, 1)  # (disc_hist - 1, B, D) cached, zero FK!
        o_hist = self.mdp.add_noise(o_hist)
        o_hist0, a_prev0 = o_hist, a_prev

        self._set_requires_grad(self.wm, False)
        self._set_requires_grad(self.critic, False)
        self._set_requires_grad(self.disc, False)
        self.disc.eval()

        # Precompute SIL targets before building the 32-step imagination graph to minimize peak VRAM
        if cfg.sil > 0:
            G_rec, rec_ok, a_rec = self._real_returns(s, disc_pre, xi_n)
            with torch.no_grad():
                A = (G_rec - self._V(self.critic_input_c(S0, cmd, xi_n))) * rec_ok
                self.sil_diag[0].copy_((A > 0).float().sum() / rec_ok.sum().clamp(min=1))
                sil_wgt = torch.clamp(A / (A.abs().mean() + 1e-6), 0, cfg.sil_wmax)

        Ss, As, Aps, FFs = [], [], [], []
        for _ in range(self.HZ):
            Aps.append(a_prev)
            S, a_prev, o_hist, foot_f = self.imag_step(S, o_hist, a_prev, cmd, xi, xi_n)
            Ss.append(S), As.append(a_prev), FFs.append(foot_f)

        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        cmd_all = cmd.unsqueeze(0).expand(self.HZ, -1, -1).flatten(0, 1)
        A_flat, Ap_flat, FF_flat = flat(As), flat(Aps), flat(FFs)
        r_task, d = self.reward_term(S_all, cmd_all, A_flat, Ap_flat, FF_flat)
        r_task, d = r_task.view(self.HZ, B), d.view(self.HZ, B)

        # Differentiable AMP style reward over strided temporal windows
        disc_imag = self.mdp.disc_frame(S_all).view(self.HZ, B, -1)
        disc_seq = torch.cat((disc_pre, disc_imag), dim=0)  # (disc_hist - 1 + HZ, B, D)
        r_style = self._style_reward(disc_seq, grad_scale=cfg.amp_grad_scale)

        style_skip = is_standing_cmd(cmd, self.mdp.cfg.standing_threshold) | s["skip_disc"]
        r = torch.where(
            style_skip.unsqueeze(0),
            r_task,
            cfg.task_style_lerp * r_task + (1.0 - cfg.task_style_lerp) * r_style,
        )

        v_boot = self._V(self.critic_input_c(S, cmd, xi_n))
        J_ret, c_t, c_H = actor_objective(r, d, v_boot, cfg.gamma, loop_cumprod=True)
        r_sum = (c_t * r).detach().sum(0)
        r_task_mean = r_task.detach().mean()
        r_style_mean = r_style.detach().masked_fill(style_skip.unsqueeze(0), 0.0).mean()
        rews, dones = r.detach(), d.detach()

        loss = -J_ret.mean()
        if cfg.pi_sym > 0 and self.mirror is not None:
            a0_mir = self.pi(self.mirror.obs(o_hist0), a_prev=self.mirror.joints(a_prev0))
            l_sym = ((a0_mir - self.mirror.joints(As[0])) ** 2).mean()
            loss = loss + cfg.pi_sym * l_sym
        if cfg.sil > 0:
            l_sil = (sil_wgt * (((As[0] - a_rec) * self.alpha) ** 2).mean(-1)).mean()
            loss = loss + cfg.sil * l_sil
            self.sil_diag[1].copy_(l_sil.detach())

        if cfg.v_gcons > 0:
            for St in Ss[:-1]:
                for x in St:
                    x.retain_grad()

        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.v_gcons > 0:
            gc_T, gc_m = self._value_grad_targets(
                Ss, r, d, c_t, v_boot, S_all, cmd_all, A_flat, Ap_flat, FF_flat, style_skip,
                disc_pre, disc_imag[-1],
            )

        gn = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
        if cfg.pi_clip_value > 0:
            nn.utils.clip_grad_value_(self.pi.parameters(), cfg.pi_clip_value)
        self._gated_step(gn)
        if self.pi_avg is not None:
            if self._pi_avg_n > 0:
                self._ema_update()
            else:
                self.pi_avg.update_parameters(self.pi)

        self._set_requires_grad(self.wm, True)
        self._set_requires_grad(self.critic, True)
        self._set_requires_grad(self.disc, True)
        self.disc.train()

        # Critic fit (GAE + optional value-gradient consistency)
        with torch.no_grad():
            Ss_det = [tuple(x.detach() for x in St) for St in Ss]
            S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i] for St in Ss_det])), 0).flatten(0, 1) for i in range(6))
            cmd_c = cmd.unsqueeze(0).expand(self.HZ + 1, -1, -1).flatten(0, 1)
            xi_c = xi_n.unsqueeze(0).expand(self.HZ + 1, -1, -1).flatten(0, 1)
            X = self.critic_input_c(S_c, cmd_c, xi_c).view(self.HZ + 1, B, -1)
        self.critic.norm.update(X)
        with torch.no_grad():
            if cfg.v_clip > 0:
                v_raw = self.critic(X)
                self.v_sat.mul_(0.98).add_(0.02 * (v_raw.abs() > cfg.v_clip).float().mean())
            targets = self._clip_v(self.gae_targets_c(v_raw, rews, dones)) if cfg.v_clip_raw else self.gae_targets_c(self._V(X), rews, dones)

        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // cfg.critic_minibatches
        if cfg.v_gcons > 0:
            gc_scale = self._gc_scale(S_c, B)
            gc_S = tuple(x[B : self.HZ * B] for x in S_c)
            gc_cmd, gc_xi = cmd_c[B : self.HZ * B], xi_c[B : self.HZ * B]

        v_loss = torch.zeros((), device=self.dev)
        for ep in range(cfg.critic_epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(cfg.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = self.critic_loss_c(Xf[idx], Yf[idx])
                v_tot = v_loss
                if cfg.v_gcons > 0 and ep < cfg.v_gcons_epochs:
                    gi = torch.randint(0, gc_m.shape[0], (min(cfg.v_gcons_n, gc_m.shape[0]),), device=self.dev)
                    sur, gc_err, gc_cos = self._gcons_loss(
                        tuple(x[gi] for x in gc_S), gc_cmd[gi], gc_xi[gi],
                        tuple(x[gi] for x in gc_T), gc_m[gi], gc_scale,
                    )
                    v_tot = v_tot + cfg.v_gcons * sur
                    self.gc_diag[0].copy_(gc_err)
                    self.gc_diag[1].copy_(gc_cos)
                self.opt_v.zero_grad(set_to_none=True)
                v_tot.backward()
                vgn = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                if cfg.v_guard > 0:
                    l = v_loss.detach()
                    ok = torch.isfinite(l) & torch.isfinite(vgn) & ((self.v_ema <= 0) | (l < cfg.v_guard * self.v_ema))
                    self.v_skip.add_((~ok).float())
                    self.v_ema.copy_(torch.where(ok, torch.where(self.v_ema > 0, 0.99 * self.v_ema + 0.01 * l, l), self.v_ema))
                    self.opt_v.gflat.copy_(torch.where(ok, self.opt_v.gflat, 0.0))
                    self.opt_v.step(ok=ok)
                else:
                    self.opt_v.step()

        return loss.detach(), v_loss.detach(), (r_sum / self.HZ / CONTROL_DT).mean(), gn.detach(), c_H.mean().detach(), r_task_mean / CONTROL_DT, r_style_mean / CONTROL_DT

    # ---------------- Graphed simulator collection ----------------
    @torch.no_grad()
    def _collect_core(self):
        env, cg = self.env, self._cg
        o = env.observe()
        fresh = env.ep_step == 0
        self.obs_hist.copy_(torch.where(fresh[:, None, None], o.unsqueeze(1), torch.cat((self.obs_hist[:, 1:], o.unsqueeze(1)), 1)))
        self.pi.obs_norm.update(o)
        a = self.pi(self.obs_hist)
        if self.cfg.action_noise > 0:
            a = a + torch.randn_like(a) * self.cfg.action_noise
        out = env.step_core(a)
        out["disc_f1"] = self.mdp.disc_frame(unflatten_state(out["s1"]))
        wm_in, wm_inc = self.wm_norm_data_c(out["s"], out["s1"], out["a"], out["a_prev"], out["xi"])
        self.wm.in_norm.update(wm_in)
        self.wm.inc_norm.update(wm_inc)
        self.buffer.add_device(out)
        out = env.step_tail_masked(out)

        cg["r_mean"].copy_(out["r"].mean())
        cg["err_vel_xy"].copy_(out["err_vel_xy"].mean())
        cg["err_vel_yaw"].copy_(out["err_vel_yaw"].mean())
        cg["done_sum"].copy_(out["n_done"])
        cg["term_sum"].copy_(out["term"].float().sum())
        has_done = out["n_done"] > 0
        nan = torch.full((), float("nan"), device=self.dev)
        cg["ep_len"].copy_(torch.where(has_done, out["ep_len_sum"] / out["n_done"].clamp(min=1), nan))
        cg["ep_ret"].copy_(torch.where(has_done, out["ep_ret_norm_sum"] / out["n_done"].clamp(min=1), nan))

    def _collect_graphed_step(self) -> dict[str, torch.Tensor]:
        cg = self._cg
        if "r_mean" not in cg:
            for k in ("r_mean", "err_vel_xy", "err_vel_yaw", "done_sum", "term_sum", "ep_len", "ep_ret"):
                cg[k] = torch.zeros((), device=self.dev)
        self._collect_core()
        return cg

    @torch.no_grad()
    def _collect(self, steps: int, stats: dict) -> None:
        for _ in range(steps):
            core = self._collect_graphed_step()
            self.buffer.advance_host()
            self.sim_steps += self.cfg.num_envs
            stats["r"].append(core["r_mean"].clone() / CONTROL_DT)
            for k_s, k_c in (
                ("err_xy", "err_vel_xy"),
                ("err_yaw", "err_vel_yaw"),
                ("ep_len", "ep_len"),
                ("ep_ret", "ep_ret"),
                ("term", "term_sum"),
                ("done", "done_sum"),
            ):
                stats[k_s].append(core[k_c].clone())

    # ---------------- Public training entry ----------------
    def train(self) -> None:
        cfg = self.cfg
        graph_pool = torch.cuda.graph_pool_handle()
        wm_update_g = Graphed(self.wm_update, lambda: True, pool=graph_pool)
        disc_update_g = Graphed(self.disc_update, lambda: True, pool=graph_pool)
        policy_update_g = Graphed(
            self.policy_update,
            lambda: self.pi_avg is None or self._pi_avg_n > 0,
            pool=graph_pool,
        )

        stats = {"r": [], "err_xy": [], "err_yaw": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
        self._collect(cfg.warmup_steps, stats)

        log_path = os.path.join(cfg.log_dir, "train_log.csv")
        write_header = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
        log_f = open(log_path, "a")
        if write_header:
            log_f.write(
                "iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,imag_task,imag_style,"
                "pi_gradnorm,imag_survival,disc_loss,disc_gp,disc_pol,disc_demo,"
                "sim_rew,error_vel_xy,error_vel_yaw,ep_len,ep_ret_norm,term_frac,it_per_s,lr,pi_lr,nonfinite,wm_skip,v_skip,v_sat\n"
            )
            log_f.flush()

        ckpt_pool, ckpt_pending = ThreadPoolExecutor(max_workers=1), []

        def ckpt_wait(drain: bool = False) -> None:
            while ckpt_pending and (drain or ckpt_pending[0].done() or len(ckpt_pending) > 2):
                ckpt_pending.pop(0).result()

        t_start = time.time() - self.wall_offset
        t_log = time.time()
        step_acc = 0.0
        agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "itask": [], "istyle": [], "gn": [], "surv": []}

        for it in range(self.start_it, cfg.iterations):
            lr = self._lr_at(it)
            pi_mult = self._pi_mult_at(it)
            for o in (self.opt_wm, self.opt_pi, self.opt_v):
                for gparam in o.param_groups:
                    gparam["lr"].fill_(lr * (pi_mult if o is self.opt_pi else 1.0))

            step_acc += 1.0 / cfg.utd
            n = int(step_acc)
            step_acc -= n
            self._collect(n, stats)

            for _ in range(cfg.wm_batches):
                l_wm, e8 = wm_update_g()
            agg["wm"].append(l_wm), agg["wm8"].append(e8)

            # Update AMP discriminator on cached real buffer features (CUDA-graphed)
            for _ in range(cfg.disc_batches):
                disc_update_g()

            pl, vl, ir, gn, surv, itask, istyle = policy_update_g()
            if self.pi_avg is not None:
                self._pi_avg_n += 1
            agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir)
            agg["itask"].append(itask), agg["istyle"].append(istyle)
            agg["gn"].append(gn), agg["surv"].append(surv)

            if (it + 1) % cfg.log_every == 0:
                mean = lambda xs: float(sum(float(v) for v in xs) / max(len(xs), 1))  # noqa: E731
                mean_nn = lambda xs: mean([v for v in (float(v) for v in xs) if v == v])  # noqa: E731
                ips = cfg.log_every / (time.time() - t_log)
                t_log = time.time()
                wall_h = (time.time() - t_start) / 3600
                term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
                err_xy, err_yaw = mean(stats["err_xy"]), mean(stats["err_yaw"])
                row = [
                    it + 1, wall_h, self.sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]),
                    mean(agg["ir"]), mean(agg["itask"]), mean(agg["istyle"]), mean(agg["gn"]), mean(agg["surv"]),
                    float(self.disc_diag[0]), float(self.disc_diag[1]), float(self.disc_diag[2]), float(self.disc_diag[3]),
                    mean(stats["r"]), err_xy, err_yaw, mean_nn(stats["ep_len"]), mean_nn(stats["ep_ret"]), term_frac, ips,
                    lr, lr * pi_mult, int(self.nonfinite), int(self.wm_skip), int(self.v_skip), float(self.v_sat),
                ]
                log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
                log_f.flush()

                print(
                    f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f}"
                    f" (st {self.wm_diag[0]:.3f} wr {self.wm_diag[1]:.3f} res {self.wm_diag[2]:.3f})"
                    f" | disc {row[12]:.3f} gp {row[13]:.3f} (p {row[14]:+.2f} d {row[15]:+.2f})"
                    f" | pi {row[5]:.3f} v {row[6]:.3f} imag {row[7]:.2f} (t {row[8]:.2f} s {row[9]:.2f}) surv {row[11]:.2f}"
                    f" | sim_r {row[16]:.2f} err_xy {err_xy:.3f} err_yaw {err_yaw:.3f}"
                    f" ep_len {row[19]:.1f} term {term_frac:.2f} | {ips:.2f} it/s",
                    flush=True,
                )
                self.wm_skip.zero_(), self.v_skip.zero_()
                stats = {k: [] for k in stats}
                agg = {k: [] for k in agg}

            final_ck = it + 1 == cfg.iterations
            if not final_ck and (it + 1) % cfg.ckpt_every == 0:
                sd = self.pi_avg.module.state_dict() if self.pi_avg is not None else self.pi.state_dict()
                small = {
                    "pi": {k: v.detach().to("cpu", copy=True) for k, v in sd.items()},
                    "iteration": it + 1,
                    "wall_time": time.time() - t_start,
                    "sim_steps": self.sim_steps,
                    "args": asdict(cfg),
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                ckpt_wait()
                ckpt_pending.append(ckpt_pool.submit(_save_atomic, small, os.path.join(cfg.log_dir, f"ckpt_{it + 1:06d}.pt")))
            elif final_ck:
                if self.pi_avg is not None:
                    self.pi_avg.n_averaged.fill_(self._pi_avg_n)
                ck = {
                    "wm": self.wm.state_dict(),
                    "pi": self.pi_avg.module.state_dict() if self.pi_avg is not None else self.pi.state_dict(),
                    "pi_live": self.pi.state_dict(),
                    "critic": self.critic.state_dict(),
                    "disc": self.disc.state_dict(),
                    "opt_wm": self.opt_wm.state_dict(),
                    "opt_pi": self.opt_pi.state_dict(),
                    "opt_v": self.opt_v.state_dict(),
                    "opt_disc": self.opt_disc.state_dict(),
                    "iteration": it + 1,
                    "wall_time": time.time() - t_start,
                    "sim_steps": self.sim_steps,
                    "args": asdict(cfg),
                    "pi_avg": self.pi_avg.state_dict() if self.pi_avg is not None else None,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                _save_atomic(ck, os.path.join(cfg.log_dir, "last.pt"))
                small = {k: ck[k] for k in ("pi", "pi_live", "wm", "disc", "iteration", "wall_time", "sim_steps", "args", "saved_at")}
                _save_atomic(small, os.path.join(cfg.log_dir, f"ckpt_{it + 1:06d}.pt"))

        ckpt_wait(drain=True)
        ckpt_pool.shutdown()
        log_f.close()

    # ---------------- Batch GPU evaluation helper ----------------
    @staticmethod
    @torch.no_grad()
    def evaluate_checkpoint(
        ckpt_path: str,
        robot_name: str,
        num_envs: int = 64,
        steps: int = 500,
        device: str = "cuda:0",
    ) -> dict:
        """Evaluate a locomotion checkpoint across a grid of omnidirectional velocity commands."""
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        robot = get_robot(robot_name)
        kin = Kinematics(robot, device)
        mdp = MDP(kin, robot, torch.tensor(robot.default_joint_pos_list(), device=device), XiLayout(robot, device).dim, robot.sensing)
        pi, Hh = build_policy_from_ckpt(ck, robot, device)

        env = LocomotionSim(make_sim(robot), num_envs, robot, mdp, device, eval_mode=True)
        # Sweep standing, forward walk/jog, backward, lateral strafe, and turning commands
        test_cmds = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.8, 0.0, 0.0],
                [-0.4, 0.0, 0.0],
                [0.0, 0.4, 0.0],
                [0.0, -0.4, 0.0],
                [0.6, 0.0, 0.8],
                [0.6, 0.0, -0.8],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=device,
        )
        env.cmd.copy_(test_cmds[torch.arange(num_envs, device=device) % len(test_cmds)])
        env.reset(torch.arange(num_envs, device=device))

        hist = None
        lin_err = torch.zeros(num_envs, device=device)
        ang_err = torch.zeros(num_envs, device=device)
        alive_steps = torch.zeros(num_envs, device=device)
        ret = torch.zeros(num_envs, device=device)

        for _ in range(steps):
            o = env.observe()
            hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            a = pi(hist)
            out = env.step_eval(a)
            live = (~env.done_eval).float()
            S = env.state()
            v_yaw = mv3(yaw_mat(S[1]).transpose(-1, -2), S[2])
            lin_err += live * (v_yaw[:, :2] - env.cmd[:, :2]).norm(dim=-1)
            ang_err += live * (S[3][:, 2] - env.cmd[:, 2]).abs()
            ret += live * out["r"]
            alive_steps += live
            if bool(env.done_eval.all()):
                break

        denom = alive_steps.clamp(min=1.0)
        return {
            "ckpt": ckpt_path,
            "robot": robot_name,
            "num_envs": num_envs,
            "eval_steps": steps,
            "survival_rate": float((~env.failed_eval).float().mean().item()),
            "mean_ep_len": float(alive_steps.mean().item()),
            "mean_lin_vel_err": float((lin_err / denom).mean().item()),
            "mean_ang_vel_err": float((ang_err / denom).mean().item()),
            "mean_return": float(ret.mean().item()),
        }
