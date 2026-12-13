"""RoboParty RP1 (24 DoF) pure hardware, actuator, and kinematic specification.

Contains only robot-intrinsic physical constants (MJCF, PD actuators, collision geoms,
default standing pose, joint/body topology, and sagittal mirror signs).
All task/training parameters (motion weights, commands, rewards, DR, obs noise) live in
``src/tasks/amp/config/rp1/env_cfg.py``.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from dynamimic.motion import make_pkl_loader
from dynamimic.robot import RobotSpec

RP1_DIR = Path(__file__).resolve().parent
RP1_XML = RP1_DIR / "mjcf" / "robot_24dof.xml"
assert RP1_XML.exists(), f"Missing RP1 MJCF: {RP1_XML}"

RP1_FOOT_GEOM_EXPR = r"^(left|right)_foot_.*_collision$"


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(RP1_XML))
    for act in list(spec.actuators):
        spec.delete(act)
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    return spec


# Builtin position actuators matching RP1's 4 motor groups (kp, kd, effort_limit, armature)
# so RigidBodyDynamics / WarpDynamics reads exact PD gains directly from the compiled MjModel.
RP1_ACTUATORS = (
    BuiltinPositionActuatorCfg(
        target_names_expr=(
            ".*_hip_pitch_joint",
            ".*_hip_roll_joint",
            ".*_knee_joint",
            "waist_roll_joint",
            "waist_yaw_joint",
        ),
        stiffness=120.0,
        damping=7.5,
        effort_limit=140.0,
        armature=0.02908560,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=(".*_hip_yaw_joint", ".*_shoulder_pitch_joint"),
        stiffness=35.0,
        damping=2.5,
        effort_limit=55.0,
        armature=0.00884000,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
        stiffness=25.0,
        damping=1.5,
        effort_limit=64.0,
        armature=0.006266268,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=(
            ".*_shoulder_roll_joint",
            ".*_shoulder_yaw_joint",
            ".*_elbow_joint",
            ".*_wrist_joint",
        ),
        stiffness=12.5,
        damping=0.75,
        effort_limit=32.0,
        armature=0.00313313,
    ),
)

# First-match-wins regex order (catch-all ".*" last), shared by mjlab InitialStateCfg and RobotSpec.
RP1_DEFAULT_JOINT_POS: dict[str, float] = {
    "left_hip_pitch_joint": -0.1,
    "left_knee_joint": -0.3,
    "left_ankle_pitch_joint": -0.2,
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "left_elbow_joint": -1.2,
    "right_hip_pitch_joint": 0.1,
    "right_knee_joint": 0.3,
    "right_ankle_pitch_joint": -0.2,
    "right_shoulder_pitch_joint": -0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_elbow_joint": 1.2,
    ".*": 0.0,
}

RP1_INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.78),
    joint_pos=dict(RP1_DEFAULT_JOINT_POS),
    joint_vel={".*": 0.0},
)

RP1_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    contype=1,
    conaffinity=1,
    condim={RP1_FOOT_GEOM_EXPR: 3, ".*": 1},
    priority={RP1_FOOT_GEOM_EXPR: 1, ".*": 0},
    friction={RP1_FOOT_GEOM_EXPR: (0.8,)},
)

RP1_ARTICULATION = EntityArticulationInfoCfg(
    actuators=RP1_ACTUATORS,
    soft_joint_pos_limit_factor=0.9,
)


def get_rp1_robot_cfg() -> EntityCfg:
    """Return a fresh RP1 mjlab EntityCfg."""
    return EntityCfg(
        init_state=RP1_INIT_STATE,
        collisions=(RP1_COLLISION,),
        spec_fn=get_spec,
        articulation=RP1_ARTICULATION,
    )


# Joint & body topology
RP1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_joint",
)

# Sagittal mirror signs: ankle_pitch keeps sign (+1), all other 22 joints negate (-1).
RP1_MIRROR_SIGN: tuple[float, ...] = tuple(
    1.0 if name.endswith("ankle_pitch_joint") else -1.0 for name in RP1_JOINT_NAMES
)

RP1_ACTION_SCALE: dict[str, float] = {name: 0.25 for name in RP1_JOINT_NAMES}

RP1_FOOT_BODIES: tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")
RP1_WRIST_BODIES: tuple[str, str] = ("left_wrist_link", "right_wrist_link")
RP1_KEY_BODIES: tuple[str, ...] = RP1_FOOT_BODIES + RP1_WRIST_BODIES

RP1_TRACKED_BODIES: tuple[str, ...] = (
    "base_link",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_link",
)

SPEC = RobotSpec(
    name="rp1",
    mjcf_path=str(RP1_XML),
    joint_names=RP1_JOINT_NAMES,
    tracked_bodies=RP1_TRACKED_BODIES,
    default_joint_pos=RP1_DEFAULT_JOINT_POS,
    action_scale=RP1_ACTION_SCALE,
    com_body="waist_yaw_link",
    robot_cfg=get_rp1_robot_cfg,
    load_motion=make_pkl_loader(RP1_JOINT_NAMES),
    foot_bodies=RP1_FOOT_BODIES,
    wrist_bodies=RP1_WRIST_BODIES,
    key_bodies=RP1_KEY_BODIES,
    init_height=0.78,
    mirror_lr=("left_", "right_"),
    mirror_sign=RP1_MIRROR_SIGN,
)
