"""Register RP1 AMP locomotion tasks (Flat, Rough, Perceptive)."""

from tasks import register_task

from .env_cfg import rp1_amp_env_cfg, rp1_amp_perceptive_env_cfg, rp1_amp_rough_env_cfg
from .rl_cfg import rp1_amp_perceptive_rl_cfg, rp1_amp_rl_cfg, rp1_amp_rough_rl_cfg

register_task(
    "RP1-AMP-Flat",
    env_cfg_fn=rp1_amp_env_cfg,
    rl_cfg_fn=rp1_amp_rl_cfg,
    default_log_dir="logs/rp1_amp_dynamimic",
)

register_task(
    "RP1-AMP-Rough",
    env_cfg_fn=rp1_amp_rough_env_cfg,
    rl_cfg_fn=rp1_amp_rough_rl_cfg,
    default_log_dir="logs/rp1_amp_rough",
)

register_task(
    "RP1-AMP-Perceptive",
    env_cfg_fn=rp1_amp_perceptive_env_cfg,
    rl_cfg_fn=rp1_amp_perceptive_rl_cfg,
    default_log_dir="logs/rp1_amp_perceptive",
)
