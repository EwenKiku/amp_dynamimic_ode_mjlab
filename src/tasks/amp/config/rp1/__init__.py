"""Register RP1 AMP locomotion tasks."""

from tasks import register_task

from .env_cfg import rp1_amp_env_cfg
from .rl_cfg import rp1_amp_rl_cfg

register_task(
    "RP1-AMP-Flat",
    env_cfg_fn=rp1_amp_env_cfg,
    rl_cfg_fn=rp1_amp_rl_cfg,
    default_log_dir="logs/rp1_amp_dynamimic",
)
