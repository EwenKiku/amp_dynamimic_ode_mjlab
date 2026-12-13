"""Domain randomization and simulator context vector ``xi`` (seen by world model and critic, hidden from policy).

Model-field DR (friction, CoM shift/mass, link mass, PD gains, armature, damping, wrist payload)
is configured via ``EventsCfg.startup`` (``StartupDRCfg``) in each task's ``env_cfg.py`` and applied
once per env at startup so CUDA-graph collection remains 100% intact.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .config import StartupDRCfg

if TYPE_CHECKING:
    from .robot import RobotSpec


class XiLayout:
    """Slices of ``xi`` and its affine normalization (center, half-range)."""

    def __init__(self, robot: RobotSpec, device: str, dr_cfg: StartupDRCfg = StartupDRCfg()):
        c = dr_cfg
        J = robot.num_joints
        self.slices: dict[str, slice] = {}
        centers, scales = [], []

        def add(name: str, center: list[float], scale: list[float]):
            n = sum(sl.stop - sl.start for sl in self.slices.values())
            self.slices[name] = slice(n, n + len(center))
            centers.extend(center), scales.extend(scale)

        lo, hi = c.friction_range
        add("friction", [(lo + hi) / 2], [max((hi - lo) / 2, 1e-6)])
        add("joint_offset", [0.0] * J, [max(c.joint_offset_range, 1e-6)] * J)
        add("com", [0.0] * 3, [0.05] * 3)
        if c.com_mass_range is not None:
            add("com_mass", [sum(c.com_mass_range) / 2], [max((c.com_mass_range[1] - c.com_mass_range[0]) / 2, 1e-6)])
        self.link_bodies: list[str] = []
        if c.link_mass_range is not None:
            m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
            excl = (robot.com_body, *c.link_mass_exclude)
            self.link_bodies = [
                m.body(b).name
                for b in range(1, m.nbody)
                if not any(re.fullmatch(p, m.body(b).name) for p in excl)
            ]
            add(
                "link_mass",
                [sum(c.link_mass_range) / 2] * len(self.link_bodies),
                [max((c.link_mass_range[1] - c.link_mass_range[0]) / 2, 1e-6)] * len(self.link_bodies),
            )
        if c.wrist_payload > 0:
            add("payload", [c.wrist_payload / 2] * 2, [c.wrist_payload / 2] * 2)
        if c.pd_kp_range is not None or c.pd_kd_range is not None:
            add("kp", [1.0] * J, [0.2] * J)
            add("kd", [1.0] * J, [0.5] * J)
        if c.armature_range is not None:
            add(
                "armature",
                [sum(c.armature_range) / 2] * J,
                [max((c.armature_range[1] - c.armature_range[0]) / 2, 1e-6)] * J,
            )
        if c.damping_range is not None:
            add(
                "damping",
                [sum(c.damping_range) / 2] * J,
                [max((c.damping_range[1] - c.damping_range[0]) / 2, 1e-6)] * J,
            )

        self.dim = len(centers)
        self.center = torch.tensor(centers, device=device)
        self.scale = torch.tensor(scales, device=device)

    def normalize(self, xi: torch.Tensor) -> torch.Tensor:
        return (xi - self.center) / self.scale

    def get(self, xi: torch.Tensor, name: str) -> torch.Tensor:
        return xi[..., self.slices[name]]


class DomainRandomizer:
    """Applies per-env startup DR (physics/model fields) and per-episode masked joint encoder offsets."""

    def __init__(
        self,
        robot: RobotSpec,
        layout: XiLayout,
        env,
        eval_mode: bool,
        dr_cfg: StartupDRCfg = StartupDRCfg(),
    ):
        self.cfg, self.spec, self.layout, self.env = dr_cfg, robot, layout, env
        self.eval_mode = eval_mode
        c, sim, ent, dev = self.cfg, env.sim, env.robot, env.device
        self.J = robot.num_joints
        self.com_body_id = ent.indexing.body_ids[ent.find_bodies(robot.com_body)[0][0]]
        self.joint_offset_half = float(c.joint_offset_range)
        geom_names = ent.geom_names
        self.friction_geoms = (
            ent.indexing.geom_ids
            if c.friction_geoms is None
            else ent.indexing.geom_ids[[i for i, n in enumerate(geom_names) if re.fullmatch(c.friction_geoms, n)]]
        )
        # Match plane/terrain geoms (body 0 world or body "terrain")
        terrain_ids = [0]
        try:
            terrain_ids.append(int(sim.mj_model.body("terrain").id))
        except KeyError:
            pass
        g_bid = torch.as_tensor(sim.mj_model.geom_bodyid, device=dev)
        g_mask = torch.zeros_like(g_bid, dtype=torch.bool)
        for tid in terrain_ids:
            g_mask |= g_bid == tid
        self.ground_geoms = torch.nonzero(g_mask).flatten()
        self.dof_ids = ent.indexing.joint_v_adr

        # Resolve mjlab dr terms (applied once per env at startup so CUDA-graph collection stays enabled)
        self._terms: list[tuple] = []
        if c.com_mass_range is not None:
            t1, t2, t3 = c.com_shift_range
            cfg = SceneEntityCfg("robot", body_names=(robot.com_body,))
            alpha = (math.log(c.com_mass_range[0]) / 2, math.log(c.com_mass_range[1]) / 2)
            self._terms.append((dr.pseudo_inertia, cfg, dict(alpha_range=alpha, t1_range=t1, t2_range=t2, t3_range=t3)))
        if c.link_mass_range is not None:
            cfg = SceneEntityCfg("robot", body_names=tuple(f"^{re.escape(b)}$" for b in layout.link_bodies))
            alpha = (math.log(c.link_mass_range[0]) / 2, math.log(c.link_mass_range[1]) / 2)
            self._terms.append((dr.pseudo_inertia, cfg, dict(alpha_range=alpha)))
            self.link_body_ids = ent.indexing.body_ids[[ent.body_names.index(b) for b in layout.link_bodies]]
        if c.pd_kp_range is not None or c.pd_kd_range is not None:
            kp_r = c.pd_kp_range or (1.0, 1.0)
            kd_r = c.pd_kd_range or (1.0, 1.0)
            cfg = SceneEntityCfg("robot", actuator_ids=list(range(len(ent.actuators))))
            self._terms.append((dr.pd_gains, cfg, dict(kp_range=kp_r, kd_range=kd_r, operation="scale")))
        if c.armature_range is not None:
            cfg = SceneEntityCfg("robot", joint_names=(".*",))
            self._terms.append((dr.joint_armature, cfg, dict(ranges=c.armature_range, operation="scale", shared_random=False)))
        if c.damping_range is not None:
            cfg = SceneEntityCfg("robot", joint_names=(".*",))
            self._terms.append((dr.joint_damping, cfg, dict(ranges=c.damping_range, operation="scale", shared_random=False)))

        fields = {"geom_friction"}
        if c.com_mass_range is None and not eval_mode:
            fields.add("body_ipos")
        if c.wrist_payload > 0:
            wn = list(robot.wrist_bodies)
            assert len(wn) == 2, f"wrist_payload requires 2 robot.wrist_bodies (left, right), got {wn}"
            self.wrist_body_ids = ent.indexing.body_ids[[ent.body_names.index(n) for n in wn]]
            fields.add("body_mass")
        for func, cfg, _ in self._terms:
            cfg.resolve(env.scene)
            fields.update(func.model_fields)
        self.recompute = max((func.recompute for func, _, _ in self._terms), default=RecomputeLevel.none)
        if c.wrist_payload > 0:
            self.recompute = max(self.recompute, RecomputeLevel.set_const)
        sim.expand_model_fields(tuple(sorted(fields)))

    def startup(self, xi: torch.Tensor) -> None:
        c, sim, env, L = self.cfg, self.env.sim, self.env, self.layout
        N, dev = env.num_envs, env.device
        all_ids = torch.arange(N, device=dev)

        # Contact friction
        xi[:, L.slices["friction"]] = 1.0 if self.eval_mode else torch.empty(N, 1, device=dev).uniform_(*c.friction_range)
        sim.model.geom_friction[:, self.ground_geoms, 0] = c.friction_range[0] if not self.eval_mode else 1.0
        sim.model.geom_friction[:, self.friction_geoms, 0] = xi[:, L.slices["friction"]]

        # Default neutral scales before applying active DR terms
        for name in ("com_mass", "link_mass", "kp", "kd", "armature", "damping"):
            if name in L.slices:
                xi[:, L.slices[name]] = 1.0

        if not self.eval_mode:
            if c.com_mass_range is None:
                com = torch.stack([torch.empty(N, device=dev).uniform_(lo, hi) for lo, hi in c.com_shift_range], -1)
                xi[:, L.slices["com"]] = com
                sim.model.body_ipos[:, self.com_body_id] = sim.get_default_field("body_ipos")[self.com_body_id] + com

            for func, cfg, params in self._terms:
                func(env, all_ids, asset_cfg=cfg, **params)

            # Read applied model-field DR values back into xi (before wrist payload adds on top of body_mass)
            if c.com_mass_range is not None:
                b = self.com_body_id
                xi[:, L.slices["com_mass"]] = (sim.model.body_mass[:, b] / sim.get_default_field("body_mass")[b]).unsqueeze(-1)
                xi[:, L.slices["com"]] = sim.model.body_ipos[:, b] - sim.get_default_field("body_ipos")[b]
            if c.link_mass_range is not None:
                b = self.link_body_ids
                xi[:, L.slices["link_mass"]] = sim.model.body_mass[:, b] / sim.get_default_field("body_mass")[b]
            if c.pd_kp_range is not None or c.pd_kd_range is not None:
                kp = torch.ones(N, self.J, device=dev)
                kd = torch.ones(N, self.J, device=dev)
                def_gain = sim.get_default_field("actuator_gainprm")
                def_bias = sim.get_default_field("actuator_biasprm")
                for act in env.robot.actuators:
                    if hasattr(act, "stiffness") and act.stiffness is not None:
                        kp[:, act.target_ids] = act.stiffness / act.default_stiffness
                        kd[:, act.target_ids] = act.damping / act.default_damping
                    else:
                        cids = act.global_ctrl_ids
                        dkp = def_gain[cids, 0]
                        dkd = def_bias[cids, 2]
                        kp[:, act.target_ids] = torch.where(dkp != 0, sim.model.actuator_gainprm[:, cids, 0] / dkp.clamp(min=1e-9), 1.0)
                        kd[:, act.target_ids] = torch.where(dkd != 0, sim.model.actuator_biasprm[:, cids, 2] / torch.where(dkd != 0, dkd, -1.0), 1.0)
                xi[:, L.slices["kp"]] = kp
                xi[:, L.slices["kd"]] = kd
            if c.armature_range is not None:
                xi[:, L.slices["armature"]] = (
                    sim.model.dof_armature[:, self.dof_ids] / sim.get_default_field("dof_armature")[self.dof_ids]
                )
            if c.damping_range is not None:
                default = sim.get_default_field("dof_damping")[self.dof_ids]
                xi[:, L.slices["damping"]] = torch.where(
                    default > 0, sim.model.dof_damping[:, self.dof_ids] / default.clamp(min=1e-9), 1.0
                )

            if "payload" in L.slices:
                kg = torch.rand(N, 2, device=dev) * c.wrist_payload * (torch.rand(N, 1, device=dev) >= c.payload_p0)
                xi[:, L.slices["payload"]] = kg
                b = self.wrist_body_ids
                sim.model.body_mass[:, b] = sim.model.body_mass[:, b] + kg

            if self.recompute > RecomputeLevel.none:
                sim.recompute_constants(self.recompute)

    def reset(self, xi: torch.Tensor, env_ids: torch.Tensor) -> None:
        if self.eval_mode:
            return
        sl = self.layout.slices["joint_offset"]
        xi[env_ids, sl] = (2 * torch.rand(len(env_ids), self.J, device=xi.device) - 1) * self.joint_offset_half

    def reset_masked(self, xi: torch.Tensor, mask: torch.Tensor) -> None:
        if self.eval_mode:
            return
        sl = self.layout.slices["joint_offset"]
        new = (2 * torch.rand(xi.shape[0], self.J, device=xi.device) - 1) * self.joint_offset_half
        xi[:, sl] = torch.where(mask.unsqueeze(-1), new, xi[:, sl])
