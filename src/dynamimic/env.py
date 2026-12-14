"""Flat-ground velocity-conditioned AMP locomotion simulator on ThirdParty/mjlab, CUDA-graph capturable."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
import mujoco_warp._src.support as mjw_support
from mujoco_warp._src.types import ContactType as _MjwContactType
from mujoco_warp._src.types import vec5f as _mjw_vec5f
from mjlab.entity.data import EntityData
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .config import CommandCfg, EventsCfg, SimCfg, TerrainCfg
from .dr import DomainRandomizer, XiLayout
from .mdp import MAX_STEP_REWARD, MDP, flatten_state, is_standing_cmd
from .motion import CONTROL_DT
from .robot import RobotSpec
from .rotations import mat_to_quat, mv3, quat_to_mat, so3_exp, yaw_mat
from .terrains import HeightField, build_terrain_entity_cfg


def _dev_scalar(t: torch.Tensor, v) -> torch.Tensor:
    return torch.full((), v, dtype=t.dtype, device=t.device)


def _clear_state(self, env_ids=None) -> None:
    """mjlab EntityData.clear_state without host-to-device scalar syncs."""
    if self.is_actuated:
        env_ids = self._resolve_env_ids(env_ids)
        for t in (
            self.joint_pos_target, self.joint_vel_target, self.joint_effort_target,
            self.tendon_len_target, self.tendon_vel_target, self.tendon_effort_target, self.site_effort_target,
        ):
            t[env_ids] = _dev_scalar(t, 0.0)


def _sim_reset(self, env_ids=None) -> None:
    """mjlab Simulation.reset without host-to-device scalar syncs."""
    with wp.ScopedDevice(self.wp_device):
        if env_ids is None:
            self._reset_mask.fill_(True)
        else:
            self._reset_mask.fill_(False)
            self._reset_mask[env_ids] = _dev_scalar(self._reset_mask._tensor, True)
        if self.use_cuda_graph and self.reset_graph is not None:
            wp.capture_launch(self.reset_graph)
        else:
            mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)


EntityData.clear_state, Simulation.reset = _clear_state, _sim_reset

DECIMATION = 4  # 4 x 5 ms physics substeps per 50 Hz control step
PHYSICS_DT = CONTROL_DT / DECIMATION
_CONTACT_CONSTRAINT_BIT = int(_MjwContactType.CONSTRAINT)


@wp.kernel(enable_backward=False)
def _accumulate_support_wrenches_kernel(
    opt_cone: int,
    terrain_body_id: int,
    geom_bodyid: wp.array(dtype=int),
    body_to_support: wp.array(dtype=int),
    support_to_body: wp.array(dtype=int),
    contact_geom: wp.array(dtype=wp.vec2i),
    contact_pos: wp.array(dtype=wp.vec3),
    contact_frame: wp.array(dtype=wp.mat33),
    contact_friction: wp.array(dtype=_mjw_vec5f),
    contact_dim: wp.array(dtype=int),
    contact_efc_address: wp.array2d(dtype=int),
    contact_worldid: wp.array(dtype=int),
    contact_type: wp.array(dtype=int),
    contact_adhesion: wp.array(dtype=float),
    efc_force: wp.array2d(dtype=float),
    njmax: int,
    nacon: wp.array(dtype=int),
    xpos: wp.array2d(dtype=wp.vec3),
    f_scale: float,
    n_scale: float,
    sub_idx: int,
    out_w: wp.array4d(dtype=float),
):
    """Accumulate world-frame normalized contact wrenches ON each support link from terrain contacts."""
    cid = wp.tid()
    if cid >= nacon[0]:
        return
    if (contact_type[cid] & _CONTACT_CONSTRAINT_BIT) == 0:
        return
    geom = contact_geom[cid]
    b1 = geom_bodyid[geom[0]]
    b2 = geom_bodyid[geom[1]]
    sup = -1
    sign = 0.0
    if b1 == terrain_body_id:
        sup = body_to_support[b2]
        sign = 1.0
    elif b2 == terrain_body_id:
        sup = body_to_support[b1]
        sign = -1.0
    if sup < 0:
        return
    sbody = support_to_body[sup]
    wid = contact_worldid[cid]
    ft = mjw_support.contact_force_fn(
        opt_cone, contact_frame, contact_friction, contact_dim,
        contact_efc_address, contact_adhesion, efc_force,
        njmax, nacon, wid, cid, False,
    )
    ft = ft * sign
    frameT = wp.transpose(contact_frame[cid])
    f_g = frameT * wp.spatial_top(ft)
    t_g = frameT * wp.spatial_bottom(ft)
    n_b = t_g + wp.cross(contact_pos[cid] - xpos[wid, sbody], f_g)
    wp.atomic_add(out_w, wid, sub_idx, sup, 0, f_g[0] * f_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 1, f_g[1] * f_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 2, f_g[2] * f_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 3, n_b[0] * n_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 4, n_b[1] * n_scale)
    wp.atomic_add(out_w, wid, sub_idx, sup, 5, n_b[2] * n_scale)


def make_scene_cfg(
    robot: RobotSpec,
    num_envs: int,
    terrain_cfg: TerrainCfg = TerrainCfg(),
) -> SceneCfg:
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        terrain=build_terrain_entity_cfg(terrain_cfg),
        entities={"robot": robot.robot_cfg()},
    )


def make_sim(sim_cfg: SimCfg = SimCfg()) -> SimulationCfg:
    return SimulationCfg(
        njmax=sim_cfg.njmax,
        nconmax=sim_cfg.nconmax,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="pyramidal",
            solver="newton",
            iterations=100,
            ls_iterations=50,
            tolerance=1e-6,
            ccd_iterations=35,
        ),
    )


class LocomotionSim:
    """Batched omnidirectional AMP locomotion simulator with contact wrench collection & command lag."""

    def __init__(
        self,
        sim_cfg: SimulationCfg,
        num_envs: int,
        robot: RobotSpec,
        mdp: MDP,
        device: str,
        *,
        amp_data=None,
        cmd_cfg: CommandCfg = CommandCfg(),
        events_cfg: EventsCfg = EventsCfg(),
        terrain_cfg: TerrainCfg = TerrainCfg(),
        gamma: float = 0.99,
        eval_mode: bool = False,
        max_episode_steps: int = 1000,
        rsi_prob: float = 0.3,
        support_bodies: tuple[str, ...] | list[str] | None = None,
        wrench_moment_scale: float = 0.1,
    ):
        self.device = device
        self.terrain_cfg = terrain_cfg
        self.support_bodies = list(support_bodies) if support_bodies else None
        self.scene = Scene(make_scene_cfg(robot, num_envs, terrain_cfg), device=device)
        self.sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=self.scene.compile(), device=device)
        if hasattr(self.sim.wp_model.opt, "warn_overflow") and hasattr(mjwarp, "OverflowType"):
            self.sim.wp_model.opt.warn_overflow &= ~int(mjwarp.OverflowType.EPA_HORIZON)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.heightfield = (
            HeightField.from_mj_model(self.sim.mj_model, device, resolution=terrain_cfg.heightfield_res)
            if terrain_cfg.kind != "plane"
            else None
        )
        mdp.set_heightfield(self.heightfield)
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == list(robot.joint_names), self.robot.joint_names

        # Direct Warp per-link contact wrench accumulator for DynaMimic supervision & foot rewards
        self._wp_device = wp.device_from_torch(torch.device(device))
        self._terrain_body_id: int = -1
        self._body_to_support_wp = None
        self._support_to_body_wp = None
        self._wrench_f_scale: float = 1.0
        self._wrench_n_scale: float = 1.0
        self._foot_support_idx: list[int] | None = None
        mj_m = self.sim.mj_model
        tot_m = float(mj_m.body_mass[self.robot.indexing.body_ids.cpu().numpy()].sum())
        g_mag = float(torch.tensor(mj_m.opt.gravity, dtype=torch.float32).norm().item())
        self.total_weight = tot_m * g_mag
        if self.support_bodies is not None:
            self._terrain_body_id = int(mj_m.body("terrain").id)
            ent_bnames = list(self.robot.body_names)
            local_ids = [ent_bnames.index(b) for b in self.support_bodies]
            support_mj_ids = self.robot.indexing.body_ids[local_ids].cpu().tolist()
            b2s = np.full(mj_m.nbody, -1, dtype=np.int32)
            for c, bid in enumerate(support_mj_ids):
                b2s[bid] = c
            for bid in range(1, mj_m.nbody):
                if b2s[bid] >= 0 or mj_m.body_jntnum[bid] != 0:
                    continue
                anc = int(mj_m.body_parentid[bid])
                while anc > 0 and mj_m.body_jntnum[anc] == 0:
                    anc = int(mj_m.body_parentid[anc])
                if anc > 0 and b2s[anc] >= 0:
                    b2s[bid] = b2s[anc]
            self._body_to_support_wp = wp.array(b2s, dtype=int, device=self._wp_device)
            self._support_to_body_wp = wp.array(np.array(support_mj_ids, dtype=np.int32), dtype=int, device=self._wp_device)
            self._wrench_f_scale = 1.0 / self.total_weight
            self._wrench_n_scale = 1.0 / (self.total_weight * wrench_moment_scale)
            if all(b in self.support_bodies for b in robot.foot_bodies):
                self._foot_support_idx = [self.support_bodies.index(b) for b in robot.foot_bodies]

        self.N, self.J = num_envs, robot.num_joints
        self.spec, self.mdp, self.gamma = robot, mdp, gamma
        self.amp_data = amp_data
        self.cmd_cfg = cmd_cfg
        self.events_cfg = events_cfg
        self.eval_mode = eval_mode
        self.randomize = not eval_mode
        self.max_episode_steps = 10**9 if eval_mode else max_episode_steps
        self.reset_noise = not eval_mode
        self.rsi_prob = 0.0 if (eval_mode or amp_data is None) else float(rsi_prob)
        self.freeze_commands = eval_mode
        dev = self.device

        self.default_q = self.robot.data.default_joint_pos[0].clone()
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)
        self.layout = XiLayout(robot, dev, events_cfg.startup)
        assert self.layout.dim == mdp.xi_dim, (self.layout.dim, mdp.xi_dim)
        self.xi = torch.zeros(self.N, self.layout.dim, device=dev)
        self.randomizer = DomainRandomizer(robot, self.layout, self, eval_mode=eval_mode, dr_cfg=events_cfg.startup)
        self.randomizer.startup(self.xi)

        # Episode & command state
        self.cmd = torch.zeros(self.N, 3, device=dev)
        self.cmd_timer = torch.zeros(self.N, device=dev)
        self.was_standing = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.transition_timer = torch.zeros(self.N, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, self.J, device=dev)
        self.lag_lo = self.lag_hi = 0
        self.prev_target = torch.zeros(self.N, self.J, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.push_enabled = events_cfg.push.enabled and self.randomize
        self.push_timer = torch.zeros(self.N, device=dev)
        if self.push_enabled:
            self.push_timer.uniform_(*events_cfg.push.interval_s)

        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    @property
    def num_envs(self) -> int:
        return self.N

    def set_act_lag(self, lo: int, hi: int) -> None:
        assert 0 <= lo <= hi <= DECIMATION, (lo, hi)
        self.lag_lo, self.lag_hi = lo, hi

    def set_command(self, vx: float, vy: float, wz: float) -> None:
        self.cmd[:, 0] = vx
        self.cmd[:, 1] = vy
        self.cmd[:, 2] = wz

    def _sample_commands(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cmd_cfg
        dev = self.device
        vx = torch.empty(n, device=dev).uniform_(*c.lin_vel_x)
        vy = torch.empty(n, device=dev).uniform_(*c.lin_vel_y)
        wz = torch.empty(n, device=dev).uniform_(*c.ang_vel_z)
        cmd = torch.stack((vx, vy, wz), dim=-1)
        standing = torch.rand(n, device=dev) < c.rel_standing_envs
        cmd = torch.where(standing.unsqueeze(-1), torch.zeros_like(cmd), cmd)
        timer = torch.empty(n, device=dev).uniform_(*c.resampling_time_range)
        return cmd, timer

    def _default_init_state(self, n: int):
        dev = self.device
        p = torch.zeros(n, 3, device=dev)
        p[:, 2] = self.spec.init_height
        R = torch.eye(3, device=dev).unsqueeze(0).expand(n, 3, 3).clone()
        v = torch.zeros(n, 3, device=dev)
        w = torch.zeros(n, 3, device=dev)
        q = self.default_q.unsqueeze(0).expand(n, self.J).clone()
        qd = torch.zeros(n, self.J, device=dev)
        return p, R, v, w, q, qd

    def _sample_init_states(self, n: int, standing: torch.Tensor):
        dev = self.device
        rc = self.events_cfg.reset
        p, R, v, w, q, qd = self._default_init_state(n)
        if self.rsi_prob > 0.0 and self.amp_data is not None:
            rp, rR, rv, rw, rq, rqd = self.amp_data.sample_reset_states(n)
            use_rsi = (torch.rand(n, device=dev) < self.rsi_prob) & (~standing)
            m1 = use_rsi.unsqueeze(-1)
            m2 = m1.unsqueeze(-1)
            # Zero out XY offset for RSI so robots stay near origin
            rp_zero = torch.cat((torch.zeros_like(rp[:, :2]), rp[:, 2:3]), dim=-1)
            p = torch.where(m1, rp_zero, p)
            R = torch.where(m2, rR, R)
            v = torch.where(m1, rv, v)
            w = torch.where(m1, rw, w)
            q = torch.where(m1, rq, q)
            qd = torch.where(m1, rqd, qd)

        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(n, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(rc.pos)
            R = so3_exp(u(rc.rot)) @ R
            v = v + u(rc.lin_vel)
            w = w + u(rc.ang_vel)
            q = q + torch.empty_like(q).uniform_(-rc.joint_pos, rc.joint_pos)
            if rc.joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-rc.joint_vel, rc.joint_vel)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        return p, R, v, w, q, qd

    def state(self):
        idx = self.robot.indexing
        root_q = self.sim.data.qpos[:, idx.free_joint_q_adr]
        root_v = self.sim.data.qvel[:, idx.free_joint_v_adr]
        # On procedural rough terrain, keep world position so GPU HeightField queries stay exact everywhere.
        p = root_q[:, :3].clone() if self.heightfield is not None else (root_q[:, :3] - self.scene.env_origins)
        R = quat_to_mat(root_q[:, 3:7])
        w = (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        d = self.robot.data
        return (p, R, root_v[:, :3].clone(), w, d.joint_pos.clone(), d.joint_vel.clone())

    @torch.no_grad()
    def update_terrain_curriculum(self) -> float | None:
        """Promote/demote env terrain difficulty levels based on distance traversed from patch origin."""
        if self.heightfield is None or not self.terrain_cfg.curriculum or self.scene.terrain is None:
            return None
        terrain = self.scene.terrain
        if terrain.terrain_origins is None:
            return None
        idx = self.robot.indexing
        root_xy = self.sim.data.qpos[:, idx.free_joint_q_adr][:, :2]
        dist = (root_xy - self.scene.env_origins[:, :2]).norm(dim=-1)
        patch_span = min(self.terrain_cfg.patch_size)
        move_up = (dist > 0.45 * patch_span) & (self.ep_step > 100)
        move_down = (dist < 0.15 * patch_span) & (self.ep_step < 50) & (~move_up)
        all_ids = torch.arange(self.N, device=self.device)
        terrain.update_env_origins(all_ids, move_up, move_down)
        return float(terrain.terrain_levels.float().mean().item())

    def observe(self) -> torch.Tensor:
        o = self.mdp.obs(self.state(), self.a_prev, self.xi, self.cmd)
        return self.mdp.add_noise(o) if self.randomize else o

    def observe_scan(self) -> torch.Tensor | None:
        return self.mdp.height_scan(self.state(), noisy=self.randomize)

    def reset(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n, dev = len(env_ids), self.device
        if not self.freeze_commands:
            cmd, timer = self._sample_commands(n)
            self.cmd[env_ids] = cmd
            self.cmd_timer[env_ids] = timer
        else:
            cmd = self.cmd[env_ids]
        standing = is_standing_cmd(cmd, self.cmd_cfg.standing_threshold)
        self.was_standing[env_ids] = standing
        self.transition_timer.index_fill_(0, env_ids, 0.0)

        p, R, v, w, q, qd = self._sample_init_states(n, standing)
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim(q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        self.ep_step.index_fill_(0, env_ids, 0)
        self.a_prev.index_fill_(0, env_ids, 0.0)
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        if self.push_enabled:
            self.push_timer[env_ids] = torch.empty(n, device=dev).uniform_(*self.events_cfg.push.interval_s)
        self.randomizer.reset(self.xi, env_ids)

    def reset_masked(self, mask: torch.Tensor) -> None:
        """Fixed-size masked reset of all worlds where ``mask`` is True (CUDA-graph capturable)."""
        N, dev = self.N, self.device
        d, d1 = mask, mask.unsqueeze(-1)
        new_cmd, new_timer = self._sample_commands(N)
        if not self.freeze_commands:
            self.cmd.copy_(torch.where(d1, new_cmd, self.cmd))
            self.cmd_timer.copy_(torch.where(d, new_timer, self.cmd_timer))
        standing = is_standing_cmd(self.cmd, self.cmd_cfg.standing_threshold)
        self.was_standing.copy_(torch.where(d, standing, self.was_standing))
        self.transition_timer.masked_fill_(d, 0.0)

        p, R, v, w, q, qd = self._sample_init_states(N, standing)

        sim = self.sim
        sim._reset_mask.copy_(d)
        tc = torch.cuda.current_stream(self.device)
        ws = wp.get_stream(sim.wp_device)
        wp_stream = ws if ws.cuda_stream == tc.cuda_stream else wp.stream_from_torch(tc)
        with wp.ScopedDevice(sim.wp_device), wp.ScopedStream(wp_stream):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                wp.capture_launch(sim.reset_graph)
            else:
                mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)

        ed = self.robot.data
        for t in (
            ed.joint_pos_target, ed.joint_vel_target, ed.joint_effort_target,
            ed.tendon_len_target, ed.tendon_vel_target, ed.tendon_effort_target, ed.site_effort_target,
        ):
            t.masked_fill_(d.view(-1, *([1] * (t.dim() - 1))), 0.0)

        idx = self.robot.indexing
        qa, va = idx.free_joint_q_adr, idx.free_joint_v_adr
        qpos, qvel = sim.data.qpos, sim.data.qvel
        pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        qpos[:, qa] = torch.where(d1, pose, qpos[:, qa])
        qvel[:, va] = torch.where(d1, torch.cat((v, quat_apply_inverse(pose[:, 3:7], w)), -1), qvel[:, va])
        qpos[:, idx.joint_q_adr] = torch.where(d1, q, qpos[:, idx.joint_q_adr])
        qvel[:, idx.joint_v_adr] = torch.where(d1, qd, qvel[:, idx.joint_v_adr])
        ed.joint_pos_target.copy_(torch.where(d1, q, ed.joint_pos_target))

        self.ep_step.masked_fill_(d, 0)
        self.a_prev.masked_fill_(d1, 0.0)
        self.ep_disc_ret.masked_fill_(d, 0.0)
        self.ep_ret.masked_fill_(d, 0.0)
        if self.push_enabled:
            new_t = torch.empty(N, device=dev).uniform_(*self.events_cfg.push.interval_s)
            self.push_timer.copy_(torch.where(d, new_t, self.push_timer))
        self.randomizer.reset_masked(self.xi, d)

    def _update_commands_masked(self, done: torch.Tensor) -> None:
        if self.freeze_commands:
            return
        self.cmd_timer.sub_(CONTROL_DT)
        due = (self.cmd_timer <= 0.0) & (~done)
        new_cmd, new_timer = self._sample_commands(self.N)
        self.cmd.copy_(torch.where(due.unsqueeze(-1), new_cmd, self.cmd))
        self.cmd_timer.copy_(torch.where(due, new_timer, self.cmd_timer))

        standing = is_standing_cmd(self.cmd, self.cmd_cfg.standing_threshold)
        switched = (standing != self.was_standing) & (~done)
        self.was_standing.copy_(standing)
        self.transition_timer.sub_(CONTROL_DT).clamp_(min=0.0)
        self.transition_timer.copy_(
            torch.where(switched, torch.full_like(self.transition_timer, self.cmd_cfg.transition_s), self.transition_timer)
        )

    def _push_masked(self, done: torch.Tensor) -> torch.Tensor:
        """CUDA-graph-safe root velocity kicks at random intervals (applied after s1 is recorded)."""
        pc = self.events_cfg.push
        self.push_timer.sub_(CONTROL_DT)
        due = (self.push_timer <= 0.0) & ~done
        kick = torch.stack([torch.empty(self.N, device=self.device).uniform_(-h, h) for h in pc.velocity], -1)
        idx = self.robot.indexing
        root_quat = self.sim.data.qpos[:, idx.free_joint_q_adr][:, 3:7]
        va = idx.free_joint_v_adr
        dv = torch.cat((kick[:, :3], quat_apply_inverse(root_quat, kick[:, 3:6])), -1)
        qvel = self.sim.data.qvel
        qvel[:, va] = torch.where(due.unsqueeze(-1), qvel[:, va] + dv, qvel[:, va])
        new_t = torch.empty(self.N, device=self.device).uniform_(*pc.interval_s)
        self.push_timer.copy_(torch.where(due, new_t, self.push_timer))
        return due

    def step_core(self, a: torch.Tensor) -> dict[str, torch.Tensor]:
        """Step physics by DECIMATION substeps without host syncs."""
        S = self.state()
        cmd = self.cmd.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()

        target = self.default_q + xi[:, 1 : 1 + self.J] + self.alpha * a
        lagged = self.randomize and self.lag_hi > 0
        if lagged:
            lag = torch.randint(self.lag_lo, self.lag_hi + 1, (self.N,), device=self.device)
            lag = torch.where(ep_step == 0, 0, lag).unsqueeze(-1)
        else:
            self.robot.set_joint_position_target(target)

        w_all: torch.Tensor | None = (
            torch.zeros((self.N, DECIMATION, len(self.support_bodies), 6), dtype=torch.float32, device=self.device)
            if self._body_to_support_wp is not None and self.support_bodies is not None
            else None
        )
        w_all_wp = wp.from_torch(w_all, dtype=wp.float32, requires_grad=False) if w_all is not None else None
        tc = torch.cuda.current_stream(self.device)
        ws = wp.get_stream(self._wp_device)
        stream = ws if ws.cuda_stream == tc.cuda_stream else wp.stream_from_torch(tc)
        for k in range(DECIMATION):
            if lagged:
                self.robot.set_joint_position_target(torch.where(k < lag, self.prev_target, target))
            self.scene.write_data_to_sim()
            with wp.ScopedStream(stream):
                self.sim.step()
            self.scene.update(PHYSICS_DT)
            if w_all_wp is not None:
                d_wp, m_wp = self.sim.wp_data, self.sim.wp_model
                wp.launch(
                    _accumulate_support_wrenches_kernel,
                    dim=d_wp.naconmax,
                    inputs=[
                        int(m_wp.opt.cone), self._terrain_body_id, m_wp.geom_bodyid,
                        self._body_to_support_wp, self._support_to_body_wp,
                        d_wp.contact.geom, d_wp.contact.pos, d_wp.contact.frame, d_wp.contact.friction,
                        d_wp.contact.dim, d_wp.contact.efc_address, d_wp.contact.worldid, d_wp.contact.type,
                        d_wp.contact.adhesion, d_wp.efc.force, int(d_wp.njmax), d_wp.nacon, d_wp.xpos,
                        float(self._wrench_f_scale), float(self._wrench_n_scale), k,
                    ],
                    outputs=[w_all_wp],
                    stream=stream,
                    device=self._wp_device,
                )
        if lagged:
            self.prev_target.copy_(target)

        S1 = self.state()
        foot_forces = None
        if w_all is not None and self._foot_support_idx is not None:
            # Average across 4 substeps and un-normalize back to Newtons: (N, 2, 3)
            foot_forces = w_all[:, :, self._foot_support_idx, :3].mean(dim=1) * self.total_weight
        r_task = self.mdp.reward(S1, cmd, a, a_prev, foot_forces=foot_forces, total_weight=self.total_weight)
        term = self.mdp.termination(S1)
        s, s1 = flatten_state(S), flatten_state(S1)
        bad = ~(torch.isfinite(s1).all(-1) & torch.isfinite(r_task)) | (s1.abs() > 1e3).any(-1) | (r_task.abs() > 1e2)
        r_task = torch.where(bad, 0.0, r_task)
        s1 = torch.where(bad.unsqueeze(-1), s, s1)
        term = term | bad
        timeout = ep_step + 1 >= self.max_episode_steps
        done = term | timeout

        standing = is_standing_cmd(cmd, self.cmd_cfg.standing_threshold)
        skip_disc = standing | (self.transition_timer > 0.0) | bad

        v_yaw = mv3(yaw_mat(S1[1]).transpose(-1, -2), S1[2])
        err_vel_xy = torch.where(bad, 0.0, (v_yaw[:, :2] - cmd[:, :2]).norm(dim=-1))
        err_vel_yaw = torch.where(bad, 0.0, (S1[3][:, 2] - cmd[:, 2]).abs())

        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r_task
        self.ep_ret += r_task
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()

        res = {
            "s": s, "a": a.clone(), "a_prev": a_prev, "cmd": cmd, "s1": s1, "r": r_task,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "cut": done, "skip_disc": skip_disc,
            "err_vel_xy": err_vel_xy, "err_vel_yaw": err_vel_yaw,
        }
        if self.push_enabled:
            res["cut"] = done | self._push_masked(done)
        if w_all is not None:
            w_all = torch.where(bad.view(-1, 1, 1, 1), torch.zeros_like(w_all), w_all)
            res["w"] = w_all
        return res

    def step_tail_masked(self, out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Record episode stats, resample commands on timer, and run masked reset (no host sync)."""
        done = out["done"]
        dw = done.float()
        T = self.ep_step.float()
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * MAX_STEP_REWARD).clamp_min(1e-6) * dw).sum()
        self._update_commands_masked(done)
        self.reset_masked(done)
        return out

    def step_eval(self, a: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.step_core(a)
        self.failed_eval |= out["term"] & ~self.done_eval
        self.done_eval |= out["done"]
        return out


# Backwards-compatible alias
TrackingSim = LocomotionSim
