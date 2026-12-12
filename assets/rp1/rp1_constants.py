"""Self-contained RoboParty RP1 (24 DoF) robot spec for DynaMimic AMP locomotion."""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from dynamimic.dr import DomainRandCfg
from dynamimic.motion import make_pkl_loader
from dynamimic.robot import RobotSpec

RP1_DIR = Path(__file__).resolve().parent
ASSETS_DIR = RP1_DIR.parent
RP1_XML = RP1_DIR / "mjcf" / "robot_24dof.xml"
MOTION_DIR = ASSETS_DIR / "motions" / "amp_rp1"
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

RP1_DEFAULT_JOINT_POS: dict[str, float] = {
    ".*": 0.0,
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
}

# mjlab InitialStateCfg resolves patterns first-match-wins (catch-all last)
_MJLAB_DEFAULT_JOINT_POS: dict[str, float] = {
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
    joint_pos=dict(_MJLAB_DEFAULT_JOINT_POS),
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
    return EntityCfg(
        init_state=RP1_INIT_STATE,
        collisions=(RP1_COLLISION,),
        spec_fn=get_spec,
        articulation=RP1_ARTICULATION,
    )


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

# RP1 sagittal mirror signs: ankle_pitch keeps sign (+1), all other 22 joints negate (-1).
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

RP1_MOTION_WEIGHTS: dict[str, float] = {
    "idle_turn_000_R_long_002__A548": 1.0,
    "idle_turn_000_R_long_002__A548_M": 1.0,
    "idle_turn_045_R_long_002__A548": 1.0,
    "idle_turn_045_R_long_002__A548_M": 1.0,
    "jog_forward_loop_001__A026": 1.0,
    "jog_forward_loop_003__A039": 1.0,
    "jog_forward_start_003__A026": 1.0,
    "walk_180_R_001__A327": 1.0,
    "walk_180_R_001__A327_M": 1.0,
    "walk_180_R_001__A333": 1.0,
    "walk_180_R_001__A333_M": 1.0,
    "walk_180_R_002__A347": 1.0,
    "walk_180_R_002__A347_M": 1.0,
    "walk_arc_cw_loop_001__A050": 1.0,
    "walk_arc_cw_loop_001__A050_M": 1.0,
    "walk_arc_cw_loop_001__A096": 1.0,
    "walk_arc_cw_loop_001__A096_M": 1.0,
    "walk_backward_stop_006__A022": 1.0,
    "walk_ff_stop_225_001__A052": 1.0,
    "walk_ff_stop_225_001__A052_M": 1.0,
    "walk_sideway_045_loop_001__A035": 1.0,
    "walk_sideway_045_loop_001__A035_M": 1.0,
    "walk_sideway_045_start_002__A024": 1.0,
    "walk_sideway_045_start_002__A024_M": 1.0,
    "walk_sideway_135_loop_003__A023": 1.0,
    "walk_sideway_135_loop_003__A023_M": 1.0,
}

SPEC = RobotSpec(
    name="rp1",
    mjcf_path=str(RP1_XML),
    joint_names=RP1_JOINT_NAMES,
    tracked_bodies=RP1_TRACKED_BODIES,
    default_joint_pos=RP1_DEFAULT_JOINT_POS,
    action_scale=RP1_ACTION_SCALE,
    com_body="waist_yaw_link",
    com_range=((-0.03, 0.03), (-0.03, 0.03), (-0.03, 0.03)),
    robot_cfg=get_rp1_robot_cfg,
    motion_dir=str(MOTION_DIR),
    motion_glob="*.pkl",
    load_motion=make_pkl_loader(RP1_JOINT_NAMES),
    foot_bodies=RP1_FOOT_BODIES,
    wrist_bodies=RP1_WRIST_BODIES,
    key_bodies=RP1_KEY_BODIES,
    init_height=0.78,
    mirror_lr=("left_", "right_"),
    mirror_sign=RP1_MIRROR_SIGN,
    motion_weights=RP1_MOTION_WEIGHTS,
    njmax=500,
    nconmax=128,
    dr=DomainRandCfg(
        friction_range=(0.3, 1.2),
        com_mass_range=(0.85, 1.15),
        link_mass_range=(0.9, 1.1),
        pd_gain_scale=((".*", (0.85, 1.15), (0.85, 1.15)),),
        armature_range=(0.85, 1.15),
        damping_range=(0.85, 1.15),
        push_interval_s=(4.0, 8.0),
        push_velocity=(0.5, 0.5, 0.1, 0.2, 0.2, 0.2),
        wrist_payload=0.0,
        act_lag=(0, 2),
        reset_pos=(0.05, 0.05, 0.01),
        reset_rot=(0.08, 0.08, 3.14159265),
        reset_lin_vel=(0.3, 0.3, 0.1),
        reset_ang_vel=(0.2, 0.2, 0.3),
        reset_joint_pos=0.1,
        reset_joint_vel=0.1,
    ),
)
