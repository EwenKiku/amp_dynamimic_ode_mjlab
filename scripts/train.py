"""Train DynaMimic + Differentiable AMP humanoid locomotion on ThirdParty/mjlab.

Example:
    python scripts/train.py --robot rp1 --log_dir logs/rp1_amp_dynamimic
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ThirdParty", "mjlab", "src"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from dynamimic import DynaMimicRunner, TrainCfg  # noqa: E402

ON = argparse.BooleanOptionalAction


def parse_args() -> TrainCfg:
    d = TrainCfg()
    p = argparse.ArgumentParser(description="Train DynaMimic + AMP humanoid locomotion on ThirdParty/mjlab.")
    p.add_argument("--robot", type=str, default=d.robot, help="robot package under assets/ (default: rp1)")
    p.add_argument("--motion_dir", type=str, default=d.motion_dir, help="directory of .pkl AMP motion clips")
    p.add_argument("--log_dir", type=str, default=d.log_dir)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--resume", type=str, default=d.resume, help="resume from last.pt (weights + optimizers + stats)")
    p.add_argument("--init", type=str, default=d.init, help="initialize weights from checkpoint for fine-tuning")
    p.add_argument("--iterations", type=int, default=d.iterations)
    p.add_argument("--ckpt_every", type=int, default=d.ckpt_every)
    p.add_argument("--log_every", type=int, default=d.log_every)

    # Simulator, replay, and imagination
    p.add_argument("--num_envs", type=int, default=d.num_envs)
    p.add_argument("--buffer_steps", type=int, default=d.buffer_steps)
    p.add_argument("--utd", type=float, default=d.utd)
    p.add_argument("--warmup_steps", type=int, default=d.warmup_steps)
    p.add_argument("--horizon", type=int, default=d.horizon)
    p.add_argument("--hist", type=int, default=d.hist)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--lam", type=float, default=d.lam)
    p.add_argument("--action_noise", type=float, default=d.action_noise)
    p.add_argument("--amp", type=str, default=d.amp, choices=("none", "bf16"))
    p.add_argument("--max_episode_steps", type=int, default=d.max_episode_steps)
    p.add_argument("--rsi_prob", type=float, default=d.rsi_prob, help="probability of reference-state initialization on reset")

    # Velocity commands
    p.add_argument("--lin_vel_x_min", type=float, default=d.lin_vel_x_min)
    p.add_argument("--lin_vel_x_max", type=float, default=d.lin_vel_x_max)
    p.add_argument("--lin_vel_y_max", type=float, default=d.lin_vel_y_max)
    p.add_argument("--ang_vel_z_max", type=float, default=d.ang_vel_z_max)
    p.add_argument("--rel_standing_envs", type=float, default=d.rel_standing_envs)

    # AMP discriminator & differentiable style reward
    p.add_argument("--task_style_lerp", type=float, default=d.task_style_lerp)
    p.add_argument("--style_reward_scale", type=float, default=d.style_reward_scale)
    p.add_argument("--amp_grad_scale", type=float, default=d.amp_grad_scale, help="0=Critic/SIL only; (0,1]=differentiable style BPTT")
    p.add_argument("--disc_steps", type=int, default=d.disc_steps)
    p.add_argument("--disc_stride", type=int, default=d.disc_stride)
    p.add_argument("--disc_hidden", type=str, default=d.disc_hidden)
    p.add_argument("--disc_lr", type=float, default=d.disc_lr)
    p.add_argument("--disc_gp", type=float, default=d.disc_gp)
    p.add_argument("--disc_batches", type=int, default=d.disc_batches)
    p.add_argument("--disc_batch", type=int, default=d.disc_batch)
    p.add_argument("--disc_spectral_norm", action=ON, default=d.disc_spectral_norm)
    p.add_argument("--disc_mirror", action=ON, default=d.disc_mirror)
    p.add_argument("--velocity_uniform_ratio", type=float, default=d.velocity_uniform_ratio)

    # World model (DynaMimic physics-informed)
    p.add_argument("--wm_wrench_weight", type=float, default=d.wm_wrench_weight)
    p.add_argument("--wm_res_weight", type=float, default=d.wm_res_weight)
    p.add_argument("--wm_hidden", type=str, default=d.wm_hidden)
    p.add_argument("--wm_mirror", type=float, default=d.wm_mirror)
    p.add_argument("--wm_window", type=int, default=d.wm_window)
    p.add_argument("--wm_batches", type=int, default=d.wm_batches)
    p.add_argument("--wm_batch", type=int, default=d.wm_batch)

    # Policy (joint interface; ODE action dynamics)
    p.add_argument("--ode_delta_bound", type=float, default=d.ode_delta_bound)
    p.add_argument("--ode_action_margin", type=float, default=d.ode_action_margin)
    p.add_argument("--dec_hidden", type=str, default=d.dec_hidden)
    p.add_argument("--critic_hidden", type=str, default=d.critic_hidden)
    p.add_argument("--pi_batch", type=int, default=d.pi_batch)
    p.add_argument("--muon_wd", type=float, default=d.muon_wd)
    p.add_argument("--pi_muon_io", action=ON, default=d.pi_muon_io)
    p.add_argument("--pi_beta1", type=float, default=d.pi_beta1)
    p.add_argument("--pi_clip_value", type=float, default=d.pi_clip_value)
    p.add_argument("--pi_ema", type=float, default=d.pi_ema)
    p.add_argument("--pi_sym", type=float, default=d.pi_sym, help="sagittal mirror symmetry loss weight on policy actions (0 = off)")
    p.add_argument("--sil", type=float, default=d.sil)
    p.add_argument("--sil_wmax", type=float, default=d.sil_wmax)

    # Critic + Value-Gradient Consistency
    p.add_argument("--critic_epochs", type=int, default=d.critic_epochs)
    p.add_argument("--critic_minibatches", type=int, default=d.critic_minibatches)
    p.add_argument("--v_gcons", type=float, default=d.v_gcons)
    p.add_argument("--v_gcons_n", type=int, default=d.v_gcons_n)
    p.add_argument("--v_gcons_epochs", type=int, default=d.v_gcons_epochs)

    # Long-run stability guards
    p.add_argument("--v_clip", type=float, default=d.v_clip)
    p.add_argument("--v_clip_raw", action=ON, default=d.v_clip_raw)
    p.add_argument("--wm_guard", type=float, default=d.wm_guard)
    p.add_argument("--v_guard", type=float, default=d.v_guard)

    # Learning rate schedule (WSD)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--lr_decay_iters", type=int, default=d.lr_decay_iters)
    p.add_argument("--lr_stable_frac", type=float, default=d.lr_stable_frac)
    p.add_argument("--lr_min_ratio", type=float, default=d.lr_min_ratio)
    p.add_argument("--pi_warmup", type=int, default=d.pi_warmup)
    p.add_argument("--pi_lr_mult", type=float, default=d.pi_lr_mult)

    return TrainCfg(**vars(p.parse_args()))


def main() -> None:
    cfg = parse_args()
    runner = DynaMimicRunner(cfg)
    runner.train()


if __name__ == "__main__":
    main()
