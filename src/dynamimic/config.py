"""Structured configuration dataclasses for DynaMimic + Differentiable AMP locomotion.

Mirrors ``amp_ppo_mjlab``'s clean separation of concerns:
- ``assets/<robot>/<robot>_constants.py``: pure robot hardware, MJCF, actuators, and kinematics.
- ``EnvCfg``: ``sim``, ``observations``, ``commands``, ``rewards``, ``events`` (DR/reset/push), ``terminations``.
- ``RlCfg``: ``amp``, ``wm``, ``policy``, ``optim``, and training loop settings.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import tyro
import yaml


def _serialize_cfg(obj: Any) -> Any:
    """Convert nested config dicts/lists/callables into clean YAML-safe primitives."""
    if isinstance(obj, dict):
        return {k: _serialize_cfg(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_cfg(v) for v in obj]
    if callable(obj):
        return f"{obj.__module__}:{obj.__qualname__}"
    return obj


# ---------------------------------------------------------------------------
# Environment sub-configs (sim / observations / commands / rewards / events / terminations)
# ---------------------------------------------------------------------------


@dataclass
class SimCfg:
    """Simulator batch size, episode horizon, RSI ratio, and MuJoCo-Warp solver limits."""

    num_envs: int = 4096
    max_episode_steps: int = 1000
    rsi_prob: float = 0.3
    njmax: int = 500
    nconmax: int = 128


@dataclass
class SubTerrainSpec:
    """Declarative sub-terrain recipe entry (dispatched by ``dynamimic.terrains``)."""

    kind: str  # "flat", "rough", "slope", "slope_inv", "wave", "stairs_up", "stairs_down", "random_grid", "stepping_stones", "narrow_beams"
    proportion: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TerrainCfg:
    """Terrain geometry, declarative sub-terrain recipe, curriculum, and GPU heightfield settings."""

    kind: str = "plane"  # "plane" or "generator" (also accepts legacy "rough")
    num_rows: int = 6  # difficulty levels when kind != "plane"
    num_cols: int = 6  # terrain columns when kind != "plane"
    patch_size: tuple[float, float] = (8.0, 8.0)
    border_width: float = 10.0
    curriculum: bool = True
    max_init_level: int = 2
    heightfield_res: float = 0.05  # GPU differentiable heightmap cell size (m)
    sub_terrains: dict[str, SubTerrainSpec] = field(default_factory=dict)


@dataclass
class HeightScanCfg:
    """Optional robot-centric local terrain heightmap scan for perceptive policies."""

    enabled: bool = False
    size_x: tuple[float, float] = (-0.4, 1.2)  # behind / ahead of robot (m)
    size_y: tuple[float, float] = (-0.5, 0.5)  # right / left of robot (m)
    resolution: float = 0.10  # grid spacing (m)
    noise_std: float = 0.02  # per-point Gaussian elevation noise (m)
    drift_std: float = 0.0  # optional global Z bias noise (m)
    clip_range: tuple[float, float] = (-1.0, 1.0)
    encoder_type: str = "mlp"  # "mlp" or "cnn"
    encoder_hidden: tuple[int, ...] = (128,)
    encoder_out_dim: int = 64

    @property
    def grid_shape(self) -> tuple[int, int]:
        nx = max(int(round((self.size_x[1] - self.size_x[0]) / self.resolution)) + 1, 2)
        ny = max(int(round((self.size_y[1] - self.size_y[0]) / self.resolution)) + 1, 2)
        return nx, ny

    @property
    def num_points(self) -> int:
        if not self.enabled:
            return 0
        nx, ny = self.grid_shape
        return nx * ny


@dataclass
class ObservationCfg:
    """Actor proprioceptive observation noise half-widths and optional perceptive height scan."""

    enable_corruption: bool = True
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 0.5
    noise_ang_vel: float = 0.2
    noise_gravity: float = 0.05
    height_scan: HeightScanCfg = field(default_factory=HeightScanCfg)


@dataclass
class CommandCfg:
    """Omnidirectional velocity command ranges and AMP reference motion dataset settings."""

    lin_vel_x: tuple[float, float] = (-0.6, 2.5)
    lin_vel_y: tuple[float, float] = (-0.6, 0.6)
    ang_vel_z: tuple[float, float] = (-1.5, 1.5)
    rel_standing_envs: float = 0.2
    resampling_time_range: tuple[float, float] = (3.0, 5.0)
    standing_threshold: float = 0.05
    transition_s: float = 0.4
    motion_dir: str = ""
    motion_weights: dict[str, float] = field(default_factory=dict)
    velocity_uniform_ratio: float = 0.3


@dataclass
class RewardTermCfg:
    """Single reward term: differentiable ``func(ctx, **params)``, scalar ``weight``, and ``params``."""

    func: Callable[..., Any] | str
    weight: float = 0.0
    params: dict[str, float] = field(default_factory=dict)


@dataclass
class TerminationTermCfg:
    """Single termination term: ``func(S, soft=..., **params)`` and its ``params``."""

    func: Callable[..., Any] | str
    params: dict[str, float] = field(default_factory=dict)


@dataclass
class StartupDRCfg:
    """Startup physics & actuator domain randomization (applied once per env for CUDA-graph safety)."""

    friction_range: tuple[float, float] = (0.3, 1.2)
    friction_geoms: str | None = None
    com_shift_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-0.03, 0.03),
        (-0.03, 0.03),
        (-0.03, 0.03),
    )
    com_mass_range: tuple[float, float] | None = (0.85, 1.15)
    link_mass_range: tuple[float, float] | None = (0.9, 1.1)
    link_mass_exclude: tuple[str, ...] = ()
    pd_kp_range: tuple[float, float] | None = (0.85, 1.15)
    pd_kd_range: tuple[float, float] | None = (0.85, 1.15)
    armature_range: tuple[float, float] | None = (0.85, 1.15)
    damping_range: tuple[float, float] | None = (0.85, 1.15)
    joint_offset_range: float = 0.01
    act_lag: tuple[int, int] = (0, 2)
    wrist_payload: float = 0.0
    payload_p0: float = 0.25


@dataclass
class ResetNoiseCfg:
    """Per-episode reset perturbation half-ranges."""

    pos: tuple[float, float, float] = (0.05, 0.05, 0.01)
    rot: tuple[float, float, float] = (0.08, 0.08, 3.14159265)
    lin_vel: tuple[float, float, float] = (0.3, 0.3, 0.1)
    ang_vel: tuple[float, float, float] = (0.2, 0.2, 0.3)
    joint_pos: float = 0.1
    joint_vel: float = 0.1


@dataclass
class PushEventCfg:
    """Periodic root velocity kick perturbation."""

    enabled: bool = True
    interval_s: tuple[float, float] = (4.0, 8.0)
    velocity: tuple[float, float, float, float, float, float] = (0.5, 0.5, 0.1, 0.2, 0.2, 0.2)


@dataclass
class EventsCfg:
    """Domain randomization, reset perturbation, and external push events."""

    startup: StartupDRCfg = field(default_factory=StartupDRCfg)
    reset: ResetNoiseCfg = field(default_factory=ResetNoiseCfg)
    push: PushEventCfg = field(default_factory=PushEventCfg)


@dataclass
class EnvCfg:
    """Complete task environment configuration."""

    robot: str = "rp1"
    sim: SimCfg = field(default_factory=SimCfg)
    terrain: TerrainCfg = field(default_factory=TerrainCfg)
    observations: ObservationCfg = field(default_factory=ObservationCfg)
    commands: CommandCfg = field(default_factory=CommandCfg)
    rewards: tyro.conf.Suppress[dict[str, RewardTermCfg]] = field(default_factory=dict)
    events: EventsCfg = field(default_factory=EventsCfg)
    terminations: tyro.conf.Suppress[dict[str, TerminationTermCfg]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# RL algorithm sub-configs (AMP / WorldModel / Policy / Optim)
# ---------------------------------------------------------------------------


@dataclass
class AMPCfg:
    """AMP discriminator and differentiable style reward hyperparameters."""

    task_style_lerp: float = 0.55
    style_reward_scale: float = 15.0
    amp_grad_scale: float = 0.5  # 0.0 = Critic/SIL only; (0, 1] = differentiable style BPTT
    disc_steps: int = 5
    disc_stride: int = 3
    disc_hidden: tuple[int, ...] = (1024, 512, 256)
    disc_lr: float = 5e-5
    disc_gp: float = 10.0
    disc_batches: int = 1
    disc_batch: int = 1024
    disc_spectral_norm: bool = True
    disc_mirror: bool = True


@dataclass
class WorldModelCfg:
    """DynaMimic physics-informed world model hyperparameters."""

    hidden: tuple[int, ...] = (1024, 1024, 1024)
    wrench_weight: float = 1.0
    res_weight: float = 1e-3
    mirror: float = 0.5
    window: int = 8
    batches: int = 5
    batch: int = 2048
    guard: float = 5.0


@dataclass
class PolicyCfg:
    """ODE Policy, Critic, SIL, mirror symmetry, and value-gradient consistency hyperparameters."""

    hist: int = 5
    horizon: int = 32
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.0
    ode_delta_bound: float = 1.62
    ode_action_margin: float = 4.0
    dec_hidden: tuple[int, ...] = (512, 256, 128)
    critic_hidden: tuple[int, ...] = (512, 256, 128)
    batch: int = 2048
    pi_ema: float = 0.995
    pi_mirror: float = 0.5  # fraction of policy/critic imagination starts mirrored sagittally (0 = off)
    pi_sym: float = 0.5
    gait_phase: float = 1.0  # 32-step horizon double-support / flight-fraction penalty (0 = off)
    gait_max_double_frac: float = 0.30
    gait_max_flight_frac: float = 0.30
    sil: float = 1.0
    sil_wmax: float = 5.0
    critic_epochs: int = 5
    critic_minibatches: int = 4
    v_gcons: float = 0.5
    v_gcons_n: int = 4096
    v_gcons_epochs: int = 1
    v_clip: float = 10.0
    v_clip_raw: bool = True
    v_guard: float = 5.0


@dataclass
class OptimCfg:
    """Optimizer and WSD learning rate schedule hyperparameters."""

    lr: float = 4e-4
    lr_decay_iters: int = 0  # 0 = match rl.iterations
    lr_stable_frac: float = 0.7
    lr_min_ratio: float = 0.05
    pi_warmup: int = 50
    pi_lr_mult: float = 2.0
    muon_wd: float = 0.1
    pi_muon_io: bool = True
    pi_beta1: float = 0.9
    pi_clip_value: float = 0.1


@dataclass
class RlCfg:
    """Top-level training loop and algorithm configuration."""

    seed: int = 0
    iterations: int = 8000
    ckpt_every: int = 1000
    log_every: int = 50
    buffer_steps: int = 600
    utd: float = 0.4
    warmup_steps: int = 64
    amp_dtype: str = "bf16"  # "bf16" or "none"
    resume: str | None = None
    init: str | None = None
    amp: AMPCfg = field(default_factory=AMPCfg)
    wm: WorldModelCfg = field(default_factory=WorldModelCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)


@dataclass
class TrainCfg:
    """Complete task training configuration (``env`` + ``rl`` + ``log_dir``)."""

    log_dir: str = "logs/rp1_amp_dynamimic"
    run_name: str = ""
    timestamp_dir: bool = True
    tensorboard: bool = True
    env: EnvCfg = field(default_factory=EnvCfg)
    rl: RlCfg = field(default_factory=RlCfg)

    def __post_init__(self) -> None:
        assert not (self.rl.resume and self.rl.init), "Specify at most one of rl.resume or rl.init"
        assert self.env.terrain.kind in ("plane", "generator", "rough"), f"Unsupported terrain.kind: {self.env.terrain.kind}"
        assert self.rl.amp_dtype in ("none", "bf16"), f"Unsupported amp_dtype: {self.rl.amp_dtype}"
        assert self.rl.policy.ode_delta_bound >= 0, "ode_delta_bound must be >= 0"
        assert self.rl.policy.ode_action_margin >= 0, "ode_action_margin must be >= 0"
        assert 0.0 <= self.rl.amp.task_style_lerp <= 1.0, "task_style_lerp must be in [0, 1]"
        assert 0.0 <= self.rl.amp.amp_grad_scale <= 1.0, "amp_grad_scale must be in [0, 1]"
        assert 0.0 <= self.rl.optim.lr_stable_frac < 1.0, "lr_stable_frac must be in [0, 1)"
        assert 0.0 < self.rl.optim.lr_min_ratio <= 1.0, "lr_min_ratio must be in (0, 1]"
        assert self.rl.optim.pi_warmup >= 0, "pi_warmup must be >= 0"
        assert self.rl.policy.v_gcons >= 0, "v_gcons must be >= 0"
        self.rl.policy.v_clip_raw = self.rl.policy.v_clip_raw and self.rl.policy.v_clip > 0

    def save_params(self, log_dir: str) -> None:
        """Save human-readable ``params/env.yaml`` and ``params/rl.yaml`` snapshots."""
        pdir = os.path.join(log_dir, "params")
        os.makedirs(pdir, exist_ok=True)
        with open(os.path.join(pdir, "env.yaml"), "w") as fp:
            yaml.safe_dump(_serialize_cfg(asdict(self.env)), fp, sort_keys=False)
        with open(os.path.join(pdir, "rl.yaml"), "w") as fp:
            yaml.safe_dump(_serialize_cfg(asdict(self.rl)), fp, sort_keys=False)
