"""Play an AMP motion pickle in the MuJoCo viewer.

The clip is posed kinematically (no physics): root pose and ``dof_pos`` are
written into ``qpos`` at the file's ``fps``. Joint columns are matched by
``joint_names`` when that field is present.

Example:
  python tools/replay_pkl.py --motion src/assets/motions/amp/pi_plus/walk_bwd.pkl --xml src/assets/robots/pi_plus/xmls/pi_plus.xml
  python tools/replay_pkl.py --motion src/assets/motions/amp/rp1 --xml src/assets/robots/rp1/mjcf/robot_24dof.xml
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import tyro

# GLFW key codes used by the passive viewer callback.
_KEY_SPACE = 32
_KEY_LEFT = 263
_KEY_RIGHT = 262
_KEY_UP = 265
_KEY_DOWN = 264
_KEY_R = 82


@dataclass
class PlayPklConfig:
  motion: str
  """A ``.pkl`` file or a directory of clips."""
  xml: str
  """MJCF path of the robot."""
  speed: float = 1.0
  """Playback rate relative to the clip fps."""
  loop: bool = True
  """Repeat the current clip. A directory still advances with the arrow keys."""


def load_robot_spec(xml: str) -> mujoco.MjSpec:
  path = Path(xml).expanduser().resolve()
  if not path.is_file():
    raise FileNotFoundError(path)
  return mujoco.MjSpec.from_file(str(path))


def _add_floor(spec: mujoco.MjSpec) -> None:
  """Add a lit checkerboard plane when the model has no ground."""
  for geom in spec.geoms:
    if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
      return
  spec.add_texture(
    name="ground_checker",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    mark=mujoco.mjtMark.mjMARK_EDGE,
    rgb1=[0.88, 0.90, 0.92],
    rgb2=[0.42, 0.46, 0.50],
    markrgb=[0.96, 0.96, 0.96],
    width=300,
    height=300,
  )
  material = spec.add_material(
    name="ground_checker",
    texuniform=True,
    texrepeat=[2.0, 2.0],
    reflectance=0.05,
  )
  material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "ground_checker"
  spec.worldbody.add_geom(
    name="floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[0.0, 0.0, 0.05],
    material="ground_checker",
  )
  spec.worldbody.add_light(
    name="floor_light",
    pos=[0.0, 0.0, 6.0],
    dir=[0.0, 0.0, -1.0],
    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    castshadow=False,
    diffuse=[0.8, 0.8, 0.8],
    ambient=[0.45, 0.45, 0.45],
  )
  spec.visual.headlight.ambient[:] = [0.35, 0.35, 0.35]
  spec.visual.headlight.diffuse[:] = [0.7, 0.7, 0.7]
  spec.visual.headlight.active = 1


def _to_wxyz(quat: np.ndarray, order: str) -> np.ndarray:
  if order == "wxyz":
    return quat
  if order == "xyzw":
    return quat[..., [3, 0, 1, 2]]
  raise ValueError(f"Unsupported quaternion order {order!r}.")


@dataclass
class Clip:
  path: Path
  fps: float
  root_pos: np.ndarray
  root_rot: np.ndarray
  dof_pos: np.ndarray
  joint_ids: np.ndarray
  """Column in ``dof_pos`` for each hinge, in model joint order."""

  @property
  def n_frames(self) -> int:
    return int(self.root_pos.shape[0])


def _free_qpos_adr(model: mujoco.MjModel) -> int:
  free = [
    int(model.jnt_qposadr[jid])
    for jid in range(model.njnt)
    if int(model.jnt_type[jid]) == mujoco.mjtJoint.mjJNT_FREE
  ]
  if len(free) != 1:
    raise ValueError(f"Expected one free joint, found {len(free)}.")
  return free[0]


def _hinge_joints(model: mujoco.MjModel) -> list[tuple[str, int]]:
  hinges: list[tuple[str, int]] = []
  for jid in range(model.njnt):
    if int(model.jnt_type[jid]) == mujoco.mjtJoint.mjJNT_FREE:
      continue
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
    if name is None:
      continue
    if int(model.jnt_type[jid]) != mujoco.mjtJoint.mjJNT_HINGE:
      raise ValueError(f"Joint {name!r} is not a hinge. This player only poses hinges.")
    hinges.append((name, int(model.jnt_qposadr[jid])))
  return hinges


def load_clip(path: Path, model: mujoco.MjModel) -> Clip:
  with path.open("rb") as f:
    raw = pickle.load(f)
  fps = float(np.asarray(raw["fps"]).reshape(-1)[0])
  root_pos = np.asarray(raw["root_pos"], dtype=np.float64)
  order = raw.get("quaternion_order", "wxyz")
  if not isinstance(order, str):
    order = str(np.asarray(order).item())
  root_rot = _to_wxyz(np.asarray(raw["root_rot"], dtype=np.float64), order)
  root_rot = root_rot / np.linalg.norm(root_rot, axis=-1, keepdims=True)
  dof_pos = np.asarray(raw["dof_pos"], dtype=np.float64)
  if root_pos.shape[0] != dof_pos.shape[0] or root_pos.shape[0] < 2:
    raise ValueError(f"{path.name} needs at least 2 aligned root and dof frames.")

  hinges = _hinge_joints(model)
  src_names = raw.get("joint_names", raw.get("joint_order"))
  if src_names is not None:
    src_names = [str(name) for name in list(src_names)]
    missing = [name for name, _ in hinges if name not in src_names]
    if missing:
      raise ValueError(f"{path.name} is missing joints: {missing}")
    joint_ids = np.asarray([src_names.index(name) for name, _ in hinges], dtype=np.int64)
  elif dof_pos.shape[1] == len(hinges):
    joint_ids = np.arange(len(hinges), dtype=np.int64)
  else:
    raise ValueError(
      f"{path.name} has {dof_pos.shape[1]} dofs and no joint_names. "
      f"The model has {len(hinges)} hinges."
    )
  return Clip(path, fps, root_pos, root_rot, dof_pos, joint_ids)


def list_clips(motion: Path) -> list[Path]:
  if motion.is_file():
    if motion.suffix != ".pkl":
      raise ValueError(f"Expected a .pkl file, got {motion}")
    return [motion]
  if motion.is_dir():
    clips = sorted(motion.glob("*.pkl"))
    if not clips:
      raise FileNotFoundError(f"No .pkl files in {motion}")
    return clips
  raise FileNotFoundError(motion)


def apply_frame(model: mujoco.MjModel, data: mujoco.MjData, clip: Clip, frame: int) -> None:
  hinges = _hinge_joints(model)
  free = _free_qpos_adr(model)
  data.qpos[:] = 0.0
  data.qvel[:] = 0.0
  data.qpos[free : free + 3] = clip.root_pos[frame]
  data.qpos[free + 3 : free + 7] = clip.root_rot[frame]
  dof = clip.dof_pos[frame]
  for column, (_, adr) in zip(clip.joint_ids, hinges, strict=True):
    data.qpos[adr] = dof[int(column)]
  mujoco.mj_forward(model, data)


class _Playback:
  def __init__(self, n_clips: int, speed: float) -> None:
    self.paused = False
    self.speed = speed
    self.clip_index = 0
    self.frame = 0
    self.restart = False
    self.n_clips = n_clips

  def on_key(self, key: int) -> None:
    if key == _KEY_SPACE:
      self.paused = not self.paused
    elif key == _KEY_RIGHT:
      self.clip_index = (self.clip_index + 1) % self.n_clips
      self.frame = 0
      self.restart = True
    elif key == _KEY_LEFT:
      self.clip_index = (self.clip_index - 1) % self.n_clips
      self.frame = 0
      self.restart = True
    elif key == _KEY_UP:
      self.speed = min(self.speed * 1.25, 8.0)
    elif key == _KEY_DOWN:
      self.speed = max(self.speed / 1.25, 0.125)
    elif key == _KEY_R:
      self.frame = 0
      self.restart = True


def main() -> None:
  cfg = tyro.cli(PlayPklConfig)
  motion = Path(cfg.motion).expanduser().resolve()
  paths = list_clips(motion)
  spec = load_robot_spec(cfg.xml)
  _add_floor(spec)
  model = spec.compile()
  data = mujoco.MjData(model)
  clips = [load_clip(path, model) for path in paths]
  free_adr = _free_qpos_adr(model)
  play = _Playback(len(clips), cfg.speed)

  print(f"[INFO] xml={cfg.xml}  clips={len(clips)}")
  print("space pause | left/right clip | up/down speed | r restart | close window to quit")

  with mujoco.viewer.launch_passive(model, data, key_callback=play.on_key) as viewer:
    viewer.cam.distance = 3.2
    viewer.cam.elevation = -15.0
    viewer.cam.azimuth = 135.0
    viewer.cam.lookat[:] = clips[0].root_pos[0]
    last = time.perf_counter()
    accum = 0.0
    shown = -1
    while viewer.is_running():
      now = time.perf_counter()
      dt = now - last
      last = now
      clip = clips[play.clip_index]
      if shown != play.clip_index or play.restart:
        print(
          f"[clip] {clip.path.name}  {clip.n_frames} frames @ {clip.fps:g} Hz  "
          f"speed={play.speed:.2f}x"
        )
        shown = play.clip_index
        play.restart = False
        accum = 0.0
      if not play.paused:
        accum += dt * play.speed
        step = 1.0 / clip.fps
        while accum >= step:
          accum -= step
          play.frame += 1
          if play.frame >= clip.n_frames:
            if cfg.loop or len(clips) == 1:
              play.frame = 0
            else:
              play.clip_index = (play.clip_index + 1) % len(clips)
              play.frame = 0
              play.restart = True
              break
      apply_frame(model, data, clips[play.clip_index], min(play.frame, clips[play.clip_index].n_frames - 1))
      viewer.cam.lookat[:] = data.qpos[free_adr : free_adr + 3]
      viewer.sync()
      time.sleep(0.001)


if __name__ == "__main__":
  main()
