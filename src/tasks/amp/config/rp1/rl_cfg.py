"""RL algorithm hyperparameters for RP1-AMP-Flat (DynaMimic + Differentiable AMP + ODE Policy)."""

from __future__ import annotations

from dynamimic.config import AMPCfg, OptimCfg, PolicyCfg, RlCfg, WorldModelCfg


def rp1_amp_rl_cfg() -> RlCfg:
    """Return RL training, AMP, world-model, ODE policy, and optimizer config for RP1."""
    return RlCfg(
        seed=0,
        iterations=8000,
        ckpt_every=1000,
        log_every=50,
        buffer_steps=600,
        utd=0.4,
        warmup_steps=64,
        amp_dtype="bf16",
        amp=AMPCfg(
            task_style_lerp=0.6,
            style_reward_scale=15.0,
            amp_grad_scale=0.5,
            disc_steps=5,
            disc_stride=3,
            disc_hidden=(1024, 512, 256),
            disc_lr=5e-5,
            disc_gp=10.0,
            disc_batches=1,
            disc_batch=1024,
            disc_spectral_norm=True,
            disc_mirror=True,
        ),
        wm=WorldModelCfg(
            hidden=(1024, 1024, 1024),
            wrench_weight=1.0,
            res_weight=1e-3,
            mirror=0.5,
            window=8,
            batches=5,
            batch=2048,
            guard=5.0,
        ),
        policy=PolicyCfg(
            hist=5,
            horizon=32,
            gamma=0.99,
            lam=0.95,
            action_noise=0.0,
            ode_delta_bound=1.62,
            ode_action_margin=4.0,
            dec_hidden=(512, 256, 128),
            critic_hidden=(512, 256, 128),
            batch=2048,
            pi_ema=0.995,
            pi_mirror=0.5,
            pi_sym=0.5,
            gait_phase=0.0,
            gait_max_double_frac=0.30,
            gait_max_flight_frac=0.30,
            sil=1.0,
            sil_wmax=5.0,
            critic_epochs=5,
            critic_minibatches=4,
            v_gcons=0.5,
            v_gcons_n=4096,
            v_gcons_epochs=1,
            v_clip=10.0,
            v_clip_raw=True,
            v_guard=5.0,
        ),
        optim=OptimCfg(
            lr=4e-4,
            lr_decay_iters=0,
            lr_stable_frac=0.7,
            lr_min_ratio=0.05,
            pi_warmup=50,
            pi_lr_mult=2.0,
            muon_wd=0.1,
            pi_muon_io=True,
            pi_beta1=0.9,
            pi_clip_value=0.1,
        ),
    )


def rp1_amp_rough_rl_cfg() -> RlCfg:
    """RL config for RP1-AMP-Rough (disables asymmetric world-coord mirroring, keeps pi_sym + disc_mirror)."""
    cfg = rp1_amp_rl_cfg()
    cfg.wm.mirror = 0.0
    cfg.policy.pi_mirror = 0.0
    cfg.policy.pi_sym = 0.5
    return cfg


def rp1_amp_perceptive_rl_cfg() -> RlCfg:
    """RL config for RP1-AMP-Perceptive (higher task priority so flat-ground AMP does not inhibit stair stepping)."""
    cfg = rp1_amp_rough_rl_cfg()
    cfg.amp.task_style_lerp = 0.72
    return cfg
