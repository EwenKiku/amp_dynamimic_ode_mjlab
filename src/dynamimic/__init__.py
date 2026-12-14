"""DynaMimic + Differentiable AMP humanoid locomotion on ThirdParty/mjlab."""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MJLAB_SRC = os.path.join(_REPO_ROOT, "ThirdParty", "mjlab", "src")
if os.path.isdir(_MJLAB_SRC) and _MJLAB_SRC not in sys.path:
    sys.path.insert(0, _MJLAB_SRC)
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from .config import (  # noqa: E402
    AMPCfg,
    CommandCfg,
    EnvCfg,
    EventsCfg,
    HeightScanCfg,
    ObservationCfg,
    OptimCfg,
    PolicyCfg,
    PushEventCfg,
    ResetNoiseCfg,
    RewardTermCfg,
    RlCfg,
    SimCfg,
    StartupDRCfg,
    SubTerrainSpec,
    TerrainCfg,
    TerminationTermCfg,
    TrainCfg,
    WorldModelCfg,
)
from .runner import DynaMimicRunner, build_policy_from_ckpt, ckpt_height_scan_cfg, ckpt_robot_name  # noqa: E402

__all__ = [
    "AMPCfg",
    "CommandCfg",
    "DynaMimicRunner",
    "EnvCfg",
    "EventsCfg",
    "HeightScanCfg",
    "ObservationCfg",
    "OptimCfg",
    "PolicyCfg",
    "PushEventCfg",
    "ResetNoiseCfg",
    "RewardTermCfg",
    "RlCfg",
    "SimCfg",
    "StartupDRCfg",
    "SubTerrainSpec",
    "TerrainCfg",
    "TerminationTermCfg",
    "TrainCfg",
    "WorldModelCfg",
    "build_policy_from_ckpt",
    "ckpt_height_scan_cfg",
    "ckpt_robot_name",
]
