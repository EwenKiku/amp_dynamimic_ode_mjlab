"""Train DynaMimic + Differentiable AMP humanoid locomotion via registered task configs.

Examples:
    python scripts/list_envs.py
    python scripts/train.py RP1-AMP-Flat
    python scripts/train.py RP1-AMP-Flat --log-dir logs/rp1_exp1 --rl.amp.style-reward-scale 5.0
    python scripts/train.py RP1-AMP-Flat --help
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ThirdParty", "mjlab", "src"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import tyro  # noqa: E402

from dynamimic import DynaMimicRunner, TrainCfg  # noqa: E402
from tasks import list_tasks, load_task_cfg  # noqa: E402

DEFAULT_TASK = "RP1-AMP-Flat"


def main() -> None:
    argv = sys.argv[1:]
    if argv and not argv[0].startswith("-"):
        task_id, cli_args = argv[0], argv[1:]
    else:
        task_id, cli_args = DEFAULT_TASK, argv

    tasks = list_tasks()
    if task_id not in tasks:
        print(f"[ERROR] Unknown task {task_id!r}. Available tasks: {', '.join(tasks)}", file=sys.stderr)
        sys.exit(2)

    default_cfg = load_task_cfg(task_id)
    cfg = tyro.cli(
        TrainCfg,
        default=default_cfg,
        args=cli_args,
        prog=f"train.py {task_id}",
        description=f"Train task {task_id} (DynaMimic + Differentiable AMP). All env/rl fields can be overridden via CLI.",
    )
    print(f"[INFO] Task: {task_id} | robot={cfg.env.robot} | log_dir={cfg.log_dir}", flush=True)
    runner = DynaMimicRunner(cfg)
    runner.train()


if __name__ == "__main__":
    main()
