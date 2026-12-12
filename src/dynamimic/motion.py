"""Motion loading utilities and control timestep constant for AMP locomotion."""

from __future__ import annotations

import pickle
from typing import Callable

import numpy as np

from .robot import MotionArrays

CONTROL_DT = 0.02  # 50 Hz policy control step


def load_pkl(path: str, joint_names: tuple[str, ...] | list[str] | None = None) -> MotionArrays:
    """Load a retargeted motion dict from ``.pkl``.

    Expected keys: ``fps``, ``root_pos`` (T, 3), ``root_rot`` (T, 4), ``dof_pos`` (T, J),
    and optional ``joint_names`` / ``quaternion_order`` (``"wxyz"`` or ``"xyzw"``).
    """
    with open(path, "rb") as f:
        d = pickle.load(f)
    p = np.asarray(d["root_pos"], dtype=np.float32)
    q = np.asarray(d["root_rot"], dtype=np.float32)
    if str(d.get("quaternion_order", "wxyz")).lower() == "xyzw":
        q = np.concatenate((q[:, 3:4], q[:, :3]), axis=-1)
    j = np.asarray(d["dof_pos"], dtype=np.float32)
    src_names = d.get("joint_names")
    if joint_names is not None and src_names is not None:
        src_list = list(src_names)
        tgt_list = list(joint_names)
        if src_list != tgt_list:
            idx = [src_list.index(n) for n in tgt_list]
            j = j[:, idx]
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    return p, q, j, fps


def make_pkl_loader(joint_names: tuple[str, ...] | list[str]) -> Callable[[str], MotionArrays]:
    """Return a ``load_motion`` callable that reads ``.pkl`` files in ``joint_names`` order."""
    names = tuple(joint_names)
    return lambda path: load_pkl(path, names)
