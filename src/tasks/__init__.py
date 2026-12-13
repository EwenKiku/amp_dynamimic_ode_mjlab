"""Task registry mirroring ``amp_ppo_mjlab``'s ``env_cfg`` + ``rl_cfg`` separation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from dynamimic.config import EnvCfg, RlCfg, TrainCfg


@dataclass(frozen=True)
class TaskSpec:
    env_cfg_fn: Callable[[], EnvCfg]
    rl_cfg_fn: Callable[[], RlCfg]
    default_log_dir: str = "logs/run"


_TASKS: dict[str, TaskSpec] = {}


def register_task(
    task_id: str,
    env_cfg_fn: Callable[[], EnvCfg],
    rl_cfg_fn: Callable[[], RlCfg],
    default_log_dir: str = "logs/run",
) -> None:
    _TASKS[task_id] = TaskSpec(env_cfg_fn=env_cfg_fn, rl_cfg_fn=rl_cfg_fn, default_log_dir=default_log_dir)


def register_all_tasks() -> None:
    """Import task packages so all built-in tasks register themselves."""
    from tasks.amp.config import rp1 as _rp1  # noqa: F401


def list_tasks() -> list[str]:
    register_all_tasks()
    return sorted(_TASKS)


def load_task_cfg(task_id: str) -> TrainCfg:
    register_all_tasks()
    if task_id not in _TASKS:
        raise KeyError(f"Unknown task {task_id!r}. Available tasks: {sorted(_TASKS)}")
    spec = _TASKS[task_id]
    return TrainCfg(
        log_dir=spec.default_log_dir,
        env=spec.env_cfg_fn(),
        rl=spec.rl_cfg_fn(),
    )
