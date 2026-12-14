"""RP1-AMP-Flat environment configuration.

Structured into modular builders matching ``amp_ppo_mjlab``:
- ``_sim()``: batch size, episode horizon, RSI ratio, MuJoCo-Warp solver limits
- ``_observations()``: actor observation noise half-widths
- ``_commands()``: omnidirectional velocity ranges & AMP reference motion dataset
- ``_rewards()``: term-by-term differentiable locomotion rewards
- ``_events()``: startup domain randomization, reset perturbations, external push
- ``_terminations()``: height & tilt termination bounds
"""

from __future__ import annotations

from pathlib import Path

from dynamimic import rewards as rew
from dynamimic import terminations as term
from dynamimic.config import (
    CommandCfg,
    EnvCfg,
    EventsCfg,
    HeightScanCfg,
    ObservationCfg,
    PushEventCfg,
    ResetNoiseCfg,
    RewardTermCfg,
    SimCfg,
    StartupDRCfg,
    SubTerrainSpec,
    TerrainCfg,
    TerminationTermCfg,
)

REPO_ROOT = Path(__file__).resolve().parents[5]
MOTION_DIR = str(REPO_ROOT / "assets" / "motions" / "amp_rp1")

# Per-clip sampling weights for assets/motions/amp_rp1/*.pkl
MOTION_WEIGHTS: dict[str, float] = {
    "idle_turn_000_R_long_002__A548": 1.0,
    "idle_turn_000_R_long_002__A548_M": 1.0,
    "idle_turn_045_R_long_002__A548": 1.0,
    "idle_turn_045_R_long_002__A548_M": 1.0,
    "jog_forward_loop_001__A026": 1.0,
    "jog_forward_loop_003__A039": 1.0,
    "jog_forward_start_003__A026": 1.0,
    "walk_180_R_001__A327": 1.0,
    "walk_180_R_001__A327_M": 1.0,
    "walk_180_R_001__A333": 1.0,
    "walk_180_R_001__A333_M": 1.0,
    "walk_180_R_002__A347": 1.0,
    "walk_180_R_002__A347_M": 1.0,
    "walk_arc_cw_loop_001__A050": 1.0,
    "walk_arc_cw_loop_001__A050_M": 1.0,
    "walk_arc_cw_loop_001__A096": 1.0,
    "walk_arc_cw_loop_001__A096_M": 1.0,
    "walk_backward_stop_006__A022": 1.0,
    "walk_ff_stop_225_001__A052": 1.0,
    "walk_ff_stop_225_001__A052_M": 1.0,
    "walk_sideway_045_loop_001__A035": 1.0,
    "walk_sideway_045_loop_001__A035_M": 1.0,
    "walk_sideway_045_start_002__A024": 1.0,
    "walk_sideway_045_start_002__A024_M": 1.0,
    "walk_sideway_135_loop_003__A023": 1.0,
    "walk_sideway_135_loop_003__A023_M": 1.0,
}


def _sim() -> SimCfg:
    return SimCfg(
        num_envs=4096,
        max_episode_steps=1000,  # 20.0 s at 50 Hz
        rsi_prob=0.3,
        njmax=500,
        nconmax=128,
    )


def _observations() -> ObservationCfg:
    return ObservationCfg(
        enable_corruption=True,
        noise_joint_pos=0.01,
        noise_joint_vel=0.5,
        noise_ang_vel=0.2,
        noise_gravity=0.05,
    )


def _commands() -> CommandCfg:
    return CommandCfg(
        lin_vel_x=(-0.6, 2.5),
        lin_vel_y=(-0.6, 0.6),
        ang_vel_z=(-1.5, 1.5),
        rel_standing_envs=0.2,
        resampling_time_range=(3.0, 5.0),
        standing_threshold=0.05,
        transition_s=0.4,
        motion_dir=MOTION_DIR,
        motion_weights=dict(MOTION_WEIGHTS),
        velocity_uniform_ratio=0.3,
    )


def _rewards() -> dict[str, RewardTermCfg]:
    return {
        # Velocity tracking (narrow + wide Gaussian + smooth L1 pull)
        "track_lin_vel_xy": RewardTermCfg(func=rew.track_lin_vel_xy_exp, weight=3.0, params={"std": 0.5}),
        "track_lin_vel_xy_wide": RewardTermCfg(func=rew.track_lin_vel_xy_exp, weight=1.5, params={"std": 1.5}),
        "track_lin_vel_xy_l1": RewardTermCfg(func=rew.track_lin_vel_xy_l1, weight=-0.5),
        "track_ang_vel_z": RewardTermCfg(func=rew.track_ang_vel_z_exp, weight=3.0, params={"std": 0.3}),
        "alive": RewardTermCfg(func=rew.is_alive, weight=1.0),
        # Standing still decoupling
        "commanded_still": RewardTermCfg(
            func=rew.commanded_still, weight=-1.5, params={"standing_threshold": 0.05}
        ),
        "stand_still_posture": RewardTermCfg(
            func=rew.stand_still_posture,
            weight=-1.5,
            params={"standing_threshold": 0.05, "arm_scale": 0.5, "hip_roll_scale": 3.0},
        ),
        # Stability & smoothness regularization
        "lin_vel_z_l2": RewardTermCfg(func=rew.lin_vel_z_l2, weight=-0.1),
        "ang_vel_xy_l2": RewardTermCfg(func=rew.ang_vel_xy_l2, weight=-0.1),
        "flat_orientation_l2": RewardTermCfg(func=rew.flat_orientation_l2, weight=-1.0),
        "joint_vel_l2": RewardTermCfg(func=rew.joint_vel_l2, weight=-2e-4),
        "action_rate_l2": RewardTermCfg(func=rew.action_rate_l2, weight=-0.05),
        "joint_pos_limits": RewardTermCfg(
            func=rew.joint_pos_limits, weight=-10.0, params={"soft_limit_factor": 0.9}
        ),
        # Differentiable foot contact rewards (driven by DynaMimic predicted contact forces)
        "feet_slide": RewardTermCfg(
            func=rew.feet_slide, weight=-0.5, params={"contact_force_threshold": 10.0}
        ),
        "feet_stumble": RewardTermCfg(func=rew.feet_stumble, weight=-2.0, params={"stumble_ratio": 5.0}),
        "landing_velocity": RewardTermCfg(
            func=rew.landing_velocity, weight=-0.5, params={"contact_force_threshold": 10.0}
        ),
        "feet_clearance": RewardTermCfg(
            func=rew.feet_clearance,
            weight=0.0,
            params={
                "target_height": 0.08,
                "foot_height_offset": 0.05,
                "contact_force_threshold": 10.0,
                "command_threshold": 0.05,
                "min_progress_ratio": 0.25,
            },
        ),
        "single_support": RewardTermCfg(
            func=rew.single_support,
            weight=0.5,
            params={"contact_force_threshold": 10.0, "standing_threshold": 0.05},
        ),
    }


def _events() -> EventsCfg:
    return EventsCfg(
        startup=StartupDRCfg(
            friction_range=(0.3, 1.2),
            com_shift_range=((-0.03, 0.03), (-0.03, 0.03), (-0.03, 0.03)),
            com_mass_range=(0.85, 1.15),
            link_mass_range=(0.9, 1.1),
            pd_kp_range=(0.85, 1.15),
            pd_kd_range=(0.85, 1.15),
            armature_range=(0.85, 1.15),
            damping_range=(0.85, 1.15),
            joint_offset_range=0.01,
            act_lag=(0, 2),
            wrist_payload=0.0,
        ),
        reset=ResetNoiseCfg(
            pos=(0.05, 0.05, 0.01),
            rot=(0.08, 0.08, 3.14159265),
            lin_vel=(0.3, 0.3, 0.1),
            ang_vel=(0.2, 0.2, 0.3),
            joint_pos=0.1,
            joint_vel=0.1,
        ),
        push=PushEventCfg(
            enabled=True,
            interval_s=(4.0, 8.0),
            velocity=(0.5, 0.5, 0.1, 0.2, 0.2, 0.2),
        ),
    )


def _terminations() -> dict[str, TerminationTermCfg]:
    return {
        "base_height": TerminationTermCfg(func=term.base_height, params={"min_height": 0.35}),
        "bad_orientation": TerminationTermCfg(func=term.bad_orientation, params={"max_tilt_deg": 60.0}),
    }


def rp1_amp_env_cfg() -> EnvCfg:
    """Assemble the complete RP1-AMP-Flat environment configuration."""
    return EnvCfg(
        robot="rp1",
        sim=_sim(),
        terrain=TerrainCfg(kind="plane"),
        observations=_observations(),
        commands=_commands(),
        rewards=_rewards(),
        events=_events(),
        terminations=_terminations(),
    )


def rp1_amp_rough_env_cfg() -> EnvCfg:
    """Assemble RP1-AMP-Rough: blind locomotion over slopes, rough noise, waves, and small steps."""
    cfg = rp1_amp_env_cfg()
    cfg.sim.num_envs = 2048
    cfg.sim.njmax = 500
    cfg.sim.nconmax = 128
    cfg.terrain = TerrainCfg(
        kind="generator",
        num_rows=6,
        num_cols=6,
        patch_size=(8.0, 8.0),
        border_width=10.0,
        curriculum=True,
        max_init_level=2,
        heightfield_res=0.05,
        sub_terrains={
            "flat": SubTerrainSpec(kind="flat", proportion=0.15),
            "random_rough": SubTerrainSpec(
                kind="rough",
                proportion=0.30,
                params={"noise_range": (0.01, 0.06), "noise_step": 0.01, "border_width": 0.25},
            ),
            "pyramid_slope": SubTerrainSpec(
                kind="slope",
                proportion=0.125,
                params={"slope_range": (0.0, 0.22), "platform_width": 2.0, "border_width": 0.25},
            ),
            "pyramid_slope_inv": SubTerrainSpec(
                kind="slope_inv",
                proportion=0.125,
                params={"slope_range": (0.0, 0.22), "platform_width": 2.0, "border_width": 0.25},
            ),
            "wave": SubTerrainSpec(
                kind="wave",
                proportion=0.15,
                params={"amplitude_range": (0.01, 0.08), "num_waves": 4, "border_width": 0.25},
            ),
            "small_stairs": SubTerrainSpec(
                kind="stairs_up",
                proportion=0.15,
                params={
                    "step_height_range": (0.01, 0.05),
                    "step_width": 0.35,
                    "platform_width": 2.5,
                    "border_width": 0.5,
                },
            ),
        },
    )
    # Slightly conservative max speed on blind rough terrain
    cfg.commands.lin_vel_x = (-0.5, 1.8)
    cfg.commands.lin_vel_y = (-0.5, 0.5)
    return cfg


def rp1_amp_perceptive_env_cfg() -> EnvCfg:
    """Assemble RP1-AMP-Perceptive: height-scan policy for up/down stairs, random grids, and slopes."""
    cfg = rp1_amp_env_cfg()
    cfg.sim.num_envs = 2048
    cfg.sim.njmax = 500
    cfg.sim.nconmax = 128
    cfg.observations.height_scan = HeightScanCfg(
        enabled=True,
        size_x=(-0.3, 0.9),
        size_y=(-0.36, 0.36),
        resolution=0.06,
        noise_std=0.015,
        drift_std=0.0,
        clip_range=(-1.0, 1.0),
        encoder_type="mlp",
        encoder_hidden=(128,),
        encoder_out_dim=64,
    )
    cfg.terrain = TerrainCfg(
        kind="generator",
        num_rows=8,
        num_cols=8,
        patch_size=(8.0, 8.0),
        border_width=10.0,
        curriculum=True,
        max_init_level=2,
        heightfield_res=0.04,
        sub_terrains={
            "flat": SubTerrainSpec(kind="flat", proportion=0.10),
            "random_rough": SubTerrainSpec(
                kind="rough",
                proportion=0.15,
                params={"noise_range": (0.01, 0.05), "noise_step": 0.01, "border_width": 0.25},
            ),
            "pyramid_slope": SubTerrainSpec(
                kind="slope",
                proportion=0.10,
                params={"slope_range": (0.0, 0.22), "platform_width": 2.0, "border_width": 0.25},
            ),
            "pyramid_slope_inv": SubTerrainSpec(
                kind="slope_inv",
                proportion=0.10,
                params={"slope_range": (0.0, 0.22), "platform_width": 2.0, "border_width": 0.25},
            ),
            "stairs_up": SubTerrainSpec(
                kind="stairs_up",
                proportion=0.25,
                params={
                    "step_height_range": (0.03, 0.16),
                    "step_width": 0.32,
                    "platform_width": 2.5,
                    "border_width": 0.5,
                },
            ),
            "stairs_down": SubTerrainSpec(
                kind="stairs_down",
                proportion=0.20,
                params={
                    "step_height_range": (0.03, 0.16),
                    "step_width": 0.32,
                    "platform_width": 2.5,
                    "border_width": 0.5,
                },
            ),
            "random_grid": SubTerrainSpec(
                kind="random_grid",
                proportion=0.10,
                params={
                    "grid_width": 0.45,
                    "grid_height_range": (0.02, 0.10),
                    "platform_width": 2.0,
                    "border_width": 0.25,
                },
            ),
        },
    )
    cfg.rewards["feet_stumble"].weight = -3.0
    cfg.rewards["feet_edge"] = RewardTermCfg(
        func=rew.feet_edge,
        weight=-2.5,
        params={
            "toe_offset": 0.10,
            "heel_offset": 0.08,
            "width_offset": 0.04,
            "edge_threshold": 0.025,
            "scale": 0.05,
            "contact_force_threshold": 10.0,
        },
    )
    cfg.rewards["feet_stair_clearance"] = RewardTermCfg(
        func=rew.feet_stair_clearance,
        weight=-3.0,
        params={
            "toe_offset": 0.12,
            "ahead_offset": 0.20,
            "margin": 0.045,
            "foot_height_offset": 0.05,
            "step_threshold": 0.02,
            "scale": 0.06,
            "contact_force_threshold": 10.0,
            "standing_threshold": 0.05,
        },
    )
    cfg.commands.lin_vel_x = (-0.4, 1.4)
    cfg.commands.lin_vel_y = (-0.4, 0.4)
    return cfg
