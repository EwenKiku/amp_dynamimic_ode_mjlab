"""Pure robot hardware & kinematic description shared by FK, MDP, and mjlab simulator.

Task-specific settings (motion datasets, domain randomization, observation noise, rewards,
and solver limits) live in ``src/tasks/<task>/config/<robot>/env_cfg.py`` — never here.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np
from mjlab.entity import EntityCfg

# (root position (T,3), root quaternion wxyz (T,4), joint positions (T,J) in joint_names order, fps)
MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]


@dataclass(frozen=True)
class RobotSpec:
    """Pure robot hardware, articulation, and kinematic topology specification."""

    name: str
    mjcf_path: str
    joint_names: tuple[str, ...]
    tracked_bodies: tuple[str, ...]
    default_joint_pos: dict[str, float]  # first-match-wins (matching mjlab InitialStateCfg)
    action_scale: dict[str, float]
    com_body: str
    robot_cfg: Callable[[], EntityCfg]
    load_motion: Callable[[str], MotionArrays]
    motion_glob: str = "*.pkl"
    foot_bodies: tuple[str, ...] = ()
    wrist_bodies: tuple[str, ...] = ()
    key_bodies: tuple[str, ...] = ()
    init_height: float = 0.78
    mirror_lr: tuple[str, str] = ("left_", "right_")
    mirror_sign: tuple[float, ...] | None = None

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def default_joint_pos_list(self) -> list[float]:
        """Resolve per-joint default positions using first-match-wins regex order (same as mjlab)."""
        out = []
        for name in self.joint_names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, name):
                    val = v
                    break
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]


def get_robot(name: str) -> RobotSpec:
    """Load ``assets.<name>.<name>_constants.SPEC`` from the repository's ``assets/`` directory."""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    return importlib.import_module(f"assets.{name}.{name}_constants").SPEC
