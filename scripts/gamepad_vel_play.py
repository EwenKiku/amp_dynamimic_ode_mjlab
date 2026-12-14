"""Play a trained DynaMimic AMP locomotion checkpoint in MuJoCo with teleop_twist_keyboard controls.

A key press latches the velocity until the next key. Focus the MuJoCo window
or this terminal.

  u    i    o
  j    k    l
  m    ,    .

Hold Shift to strafe instead of yaw:

  U    I    O
  J    K    L
  M    <    >

Hold Control for lateral-only (vx=0, wz=0); same grid, vy only:

  Ctrl+J    Ctrl+K    Ctrl+L    (left / stop / right)
  (u/i/o and m/,/. also map to vy on that layer)

a/d : strafe speed ±10% (lateral cap, independent of w/x)
q/z : linear and angular speed ±10%
w/x : forward/back speed ±10%
e/c : angular speed ±10%
Return : reset robot to standing pose
any other key : stop

Example:
  python scripts/gamepad_vel_play.py --ckpt logs/rp1_amp_dynamimic/ckpt_008000.pt
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import os
import sys
import time
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ThirdParty", "mjlab", "src"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
from mujoco import viewer as mj_viewer  # noqa: E402
import torch  # noqa: E402

from dynamimic import (  # noqa: E402
    ObservationCfg,
    SimCfg,
    TerrainCfg,
    build_policy_from_ckpt,
    ckpt_height_scan_cfg,
    ckpt_robot_name,
)
from dynamimic.dr import XiLayout  # noqa: E402
from dynamimic.env import LocomotionSim, make_sim  # noqa: E402
from dynamimic.kinematics import Kinematics  # noqa: E402
from dynamimic.mdp import MDP  # noqa: E402
from dynamimic.motion import CONTROL_DT  # noqa: E402
from dynamimic.robot import get_robot  # noqa: E402
from dynamimic.rotations import mv3, yaw_mat  # noqa: E402
from tasks import load_task_cfg  # noqa: E402

# (vx, vy, yaw) multipliers. Same layout as teleop_twist_keyboard moveBindings.
_MOVE: dict[str, tuple[int, int, int]] = {
    "u": (1, 0, 1),
    "i": (1, 0, 0),
    "o": (1, 0, -1),
    "j": (0, 0, 1),
    "k": (0, 0, 0),
    "l": (0, 0, -1),
    "m": (-1, 0, -1),
    "comma": (-1, 0, 0),
    "period": (-1, 0, 1),
}
# Shift: strafe (linear.y) instead of yaw.
_HOLONOMIC: dict[str, tuple[int, int, int]] = {
    "u": (1, 1, 0),
    "i": (1, 0, 0),
    "o": (1, -1, 0),
    "j": (0, 1, 0),
    "k": (0, 0, 0),
    "l": (0, -1, 0),
    "m": (-1, 1, 0),
    "comma": (-1, 0, 0),
    "period": (-1, -1, 0),
}
# Control: pure lateral (body y).
_STRAFE: dict[str, tuple[int, int, int]] = {
    "u": (0, 1, 0),
    "i": (0, 0, 0),
    "o": (0, -1, 0),
    "j": (0, 1, 0),
    "k": (0, 0, 0),
    "l": (0, -1, 0),
    "m": (0, 1, 0),
    "comma": (0, 0, 0),
    "period": (0, -1, 0),
}
_SPEED: dict[str, tuple[float, float]] = {
    "q": (1.1, 1.1),
    "z": (0.9, 0.9),
    "w": (1.1, 1.0),
    "x": (0.9, 1.0),
    "e": (1.0, 1.1),
    "c": (1.0, 0.9),
}
_STRAFE_SPEED: dict[str, float] = {
    "a": 1.1,
    "d": 0.9,
}
_MODIFIERS = (
    "Shift_L",
    "Shift_R",
    "Control_L",
    "Control_R",
    "Alt_L",
    "Alt_R",
    "Super_L",
    "Super_R",
    "Caps_Lock",
    "ISO_Level3_Shift",
)
_KEYSYMS = tuple(_MOVE) + tuple(_SPEED) + tuple(_STRAFE_SPEED) + _MODIFIERS + ("Return",)


class _X11Keyboard:
    """Read the X keymap once per poll. Key state stays valid while MuJoCo is focused."""

    def __init__(self, extra_keys: tuple[str, ...] = ()) -> None:
        lib = ctypes.util.find_library("X11")
        if lib is None:
            raise RuntimeError("libX11 not found")
        x11 = ctypes.cdll.LoadLibrary(lib)
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        x11.XQueryKeymap.restype = ctypes.c_int
        x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
        x11.XStringToKeysym.restype = ctypes.c_ulong
        x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XKeysymToKeycode.restype = ctypes.c_ubyte
        display = x11.XOpenDisplay(None)
        if not display:
            raise RuntimeError("Could not open the X display. Run this on the machine showing the MuJoCo window.")
        self._x11 = x11
        self._display = display
        self._buf = ctypes.create_string_buffer(32)
        self._code_to_name: dict[int, str] = {}
        for name in (*_KEYSYMS, *extra_keys):
            keysym_id = x11.XStringToKeysym(name.encode())
            code = int(x11.XKeysymToKeycode(display, keysym_id))
            if code != 0:
                self._code_to_name.setdefault(code, name)

    @property
    def code_to_name(self) -> dict[int, str]:
        return self._code_to_name

    def snapshot(self) -> set[int]:
        self._x11.XQueryKeymap(self._display, self._buf)
        raw = self._buf.raw
        return {code for code in range(256) if raw[code // 8] & (1 << (code % 8))}

    def close(self) -> None:
        if self._display:
            self._x11.XCloseDisplay(self._display)
            self._display = None


def _ramp_toward(current: float, target: float, max_delta: float) -> float:
    delta = target - current
    if abs(delta) <= max_delta:
        return target
    return current + max_delta if delta > 0 else current - max_delta


class _TeleopTwist:
    """Latch body-frame targets, then ramp vx/vy/wz each control step."""

    def __init__(
        self,
        speed: float,
        turn: float,
        *,
        strafe_speed: float | None = None,
        lin_accel: float = 1.5,
        strafe_accel: float | None = None,
        ang_accel: float = 2.0,
    ) -> None:
        self.x = 0
        self.y = 0
        self.th = 0
        self.speed = speed
        self.strafe_speed = speed if strafe_speed is None else strafe_speed
        self.turn = turn
        self.lin_accel = lin_accel
        self.strafe_accel = lin_accel if strafe_accel is None else strafe_accel
        self.ang_accel = ang_accel
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self._prev: set[int] | None = None

    def update(self, down: set[int], code_to_name: dict[int, str]) -> tuple[bool, bool]:
        """Apply rising edges. Returns ``(changed, reset_requested)``."""
        if self._prev is None:
            self._prev = set(down)
            return False, False
        rising = down - self._prev
        self._prev = set(down)
        shift = any(code_to_name.get(code) in ("Shift_L", "Shift_R") for code in down)
        control = any(code_to_name.get(code) in ("Control_L", "Control_R") for code in down)
        changed = False
        reset_req = False
        for code in sorted(rising):
            name = code_to_name.get(code)
            if name in _MODIFIERS:
                continue
            if name == "Return":
                reset_req = True
                self.x = self.y = self.th = 0
                self.vx = self.vy = self.wz = 0.0
                changed = True
                continue
            table = _HOLONOMIC if shift else (_STRAFE if control else _MOVE)
            if name in table:
                self.x, self.y, self.th = table[name]
                changed = True
            elif name in _SPEED:
                scale_v, scale_w = _SPEED[name]
                self.speed *= scale_v
                self.turn *= scale_w
                changed = True
            elif name in _STRAFE_SPEED:
                self.strafe_speed *= _STRAFE_SPEED[name]
                changed = True
            else:
                self.x = self.y = self.th = 0
                changed = True
        return changed, reset_req

    def target(self) -> tuple[float, float, float]:
        return self.x * self.speed, self.y * self.strafe_speed, self.th * self.turn

    def step(self, dt: float) -> None:
        tx, ty, tw = self.target()
        self.vx = _ramp_toward(self.vx, tx, self.lin_accel * dt)
        self.vy = _ramp_toward(self.vy, ty, self.strafe_accel * dt)
        self.wz = _ramp_toward(self.wz, tw, self.ang_accel * dt)
        if abs(self.vx) < 1e-4 and abs(tx) < 1e-6:
            self.vx = 0.0
        if abs(self.vy) < 1e-4 and abs(ty) < 1e-6:
            self.vy = 0.0
        if abs(self.wz) < 1e-4 and abs(tw) < 1e-6:
            self.wz = 0.0

    def command(self) -> tuple[float, float, float]:
        return self.vx, self.vy, self.wz


_VEL_TRACE = (
    ("vx", "m/s"),
    ("vy", "m/s"),
    ("wz", "rad/s"),
)
_VEL_HISTORY = 300


def _velocity_figure(title: str) -> mujoco.MjvFigure:
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.flg_legend = 1
    fig.flg_extend = 0
    fig.linewidth = 2.0
    fig.gridsize[0] = 3
    fig.gridsize[1] = 4
    fig.figurergba[3] = 0.55
    fig.title = title
    fig.linename[0] = "cmd"
    fig.linename[1] = "robot"
    fig.linergb[0][0], fig.linergb[0][1], fig.linergb[0][2] = 0.93, 0.45, 0.08
    fig.linergb[1][0], fig.linergb[1][1], fig.linergb[1][2] = 0.12, 0.55, 0.95
    fig.range[0][0], fig.range[0][1] = -float(_VEL_HISTORY - 1), 0.0
    fig.range[1][0], fig.range[1][1] = -0.2, 0.2
    fig.linepnt[0] = 0
    fig.linepnt[1] = 0
    return fig


def _update_velocity_figures(
    viewer,
    vel_cmd: dict[str, deque[float]],
    vel_now: dict[str, deque[float]],
    vel_figs: dict[str, mujoco.MjvFigure],
    commanded: tuple[float, float, float],
    actual: tuple[float, float, float],
) -> None:
    for (name, _unit), c, v in zip(_VEL_TRACE, commanded, actual):
        vel_cmd[name].append(c)
        vel_now[name].append(v)
        fig = vel_figs[name]
        cmd_q, now_q = vel_cmd[name], vel_now[name]
        n = len(cmd_q)
        fig.linepnt[0] = n
        fig.linepnt[1] = n
        for i in range(n):
            x = float(-i)
            fig.linedata[0][2 * i] = x
            fig.linedata[0][2 * i + 1] = float(cmd_q[-1 - i])
            fig.linedata[1][2 * i] = x
            fig.linedata[1][2 * i + 1] = float(now_q[-1 - i])
        samples = (*cmd_q, *now_q)
        lo, hi = min(samples), max(samples)
        span = max(hi - lo, 0.2)
        pad = 0.15 * span
        fig.range[0][0] = float(-(max(n, 2) - 1))
        fig.range[0][1] = 0.0
        fig.range[1][0] = float(lo - pad)
        fig.range[1][1] = float(hi + pad)

    rect = viewer.viewport
    if rect is not None and rect.width > 0 and rect.height > 0:
        height = max(int(rect.height * 0.22), 140)
        width = rect.width // len(_VEL_TRACE)
        bottom = rect.bottom + rect.height - height
        figs = []
        for idx, (name, _unit) in enumerate(_VEL_TRACE):
            vp = mujoco.MjrRect(left=rect.left + idx * width, bottom=bottom, width=width, height=height)
            figs.append((vp, vel_figs[name]))
        viewer.set_figures(figs)

    cvx, cvy, cwz = commanded
    vvx, vvy, vwz = actual
    twist_1 = "vx\nvy\nwz"
    twist_2 = (
        f"cmd {cvx:+.2f}   now {vvx:+.2f}   err {vvx - cvx:+.2f} m/s\n"
        f"cmd {cvy:+.2f}   now {vvy:+.2f}   err {vvy - cvy:+.2f} m/s\n"
        f"cmd {cwz:+.2f}   now {vwz:+.2f}   err {vwz - cwz:+.2f} rad/s"
    )
    font = mujoco.mjtFontScale.mjFONTSCALE_150.value
    viewer.set_texts([(font, mujoco.mjtGridPos.mjGRID_TOP.value, twist_1, twist_2)])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Keyboard teleop playback for DynaMimic AMP locomotion.")
    p.add_argument("task", nargs="?", default=None, help="optional task ID (e.g. RP1-AMP-Flat, RP1-AMP-Rough)")
    p.add_argument("--ckpt", "--checkpoint-file", dest="ckpt", type=str, required=True, help="checkpoint .pt file")
    p.add_argument("--robot", type=str, default=None, help="override robot name (defaults to checkpoint's robot)")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--speed", type=float, default=0.6, help="initial linear speed (m/s)")
    p.add_argument("--turn", type=float, default=0.5, help="initial yaw rate (rad/s)")
    p.add_argument("--strafe-speed", type=float, default=None, help="initial lateral speed (m/s)")
    p.add_argument("--lin-accel", type=float, default=1.5, help="|dvx/dt| ramp rate (m/s^2)")
    p.add_argument("--strafe-accel", type=float, default=None, help="|dvy/dt| ramp rate (m/s^2)")
    p.add_argument("--ang-accel", type=float, default=2.0, help="|dwz/dt| ramp rate (rad/s^2)")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    dev = args.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    task_env = load_task_cfg(args.task).env if args.task else None
    robot_name = args.robot or (task_env.robot if task_env is not None else ckpt_robot_name(ck))
    terrain_cfg = task_env.terrain if task_env is not None else TerrainCfg(kind="plane")
    sim_cfg = task_env.sim if task_env is not None else SimCfg()

    robot = get_robot(robot_name)
    kin = Kinematics(robot, dev)
    mdp = MDP(
        kin, robot, torch.tensor(robot.default_joint_pos_list(), device=dev),
        XiLayout(robot, dev).dim, ObservationCfg(enable_corruption=False, height_scan=ckpt_height_scan_cfg(ck)),
    )
    pi, Hh = build_policy_from_ckpt(ck, robot, dev)

    env = LocomotionSim(make_sim(sim_cfg), 1, robot, mdp, dev, terrain_cfg=terrain_cfg, eval_mode=True)
    env.set_command(0.0, 0.0, 0.0)
    env_ids = torch.zeros(1, dtype=torch.long, device=dev)
    terrain_patch_idx = 0
    terrain_origins = (
        env.scene.terrain.terrain_origins.reshape(-1, 3)
        if (env.scene.terrain is not None and env.scene.terrain.terrain_origins is not None)
        else None
    )

    vis_model = env.sim.mj_model
    vis_data = mujoco.MjData(vis_model)
    keys = _X11Keyboard()
    teleop = _TeleopTwist(
        args.speed,
        args.turn,
        strafe_speed=args.strafe_speed,
        lin_accel=args.lin_accel,
        strafe_accel=args.strafe_accel,
        ang_accel=args.ang_accel,
    )

    vel_cmd = {name: deque(maxlen=_VEL_HISTORY) for name, _ in _VEL_TRACE}
    vel_now = {name: deque(maxlen=_VEL_HISTORY) for name, _ in _VEL_TRACE}
    vel_figs = {name: _velocity_figure(f"{name} ({unit})") for name, unit in _VEL_TRACE}

    print(
        f"[INFO] Loaded {args.ckpt} | robot={robot_name} | hist={Hh}\n"
        "  u    i    o   (forward-left / forward / forward-right)\n"
        "  j    k    l   (turn-left / stop / turn-right)\n"
        "  m    ,    .   (back-right / back / back-left)\n"
        "  Shift + keys: strafe instead of yaw | Ctrl + j/k/l: pure lateral\n"
        "  q/z: speed ±10% | w/x: linear ±10% | a/d: strafe ±10% | e/c: yaw ±10%\n"
        "  Return: reset robot | any other key: stop",
        flush=True,
    )

    try:
        with mj_viewer.launch_passive(vis_model, vis_data) as viewer:
            env.reset(env_ids)
            hist = None
            while viewer.is_running():
                t0 = time.perf_counter()
                changed, reset_req = teleop.update(keys.snapshot(), keys.code_to_name)
                if reset_req:
                    if terrain_origins is not None:
                        terrain_patch_idx = (terrain_patch_idx + 1) % len(terrain_origins)
                        env.scene.env_origins[0].copy_(terrain_origins[terrain_patch_idx])
                        print(f"[reset] Switched to terrain patch {terrain_patch_idx + 1}/{len(terrain_origins)}", flush=True)
                    else:
                        print("[reset] Robot reset to standing pose", flush=True)
                    env.reset(env_ids)
                    hist = None
                teleop.step(CONTROL_DT)
                vx, vy, wz = teleop.command()
                if changed:
                    tx, ty, tw = teleop.target()
                    print(
                        f"[cmd] speed={teleop.speed:.2f} strafe={teleop.strafe_speed:.2f} turn={teleop.turn:.2f} | "
                        f"vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f} (tgt {tx:+.2f} {ty:+.2f} {tw:+.2f})",
                        flush=True,
                    )
                env.set_command(vx, vy, wz)
                o = env.observe()
                hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
                a = pi(hist, scan=env.observe_scan())
                out = env.step_eval(a)
                if bool(out["term"].any()):
                    env.reset(env_ids)
                    hist = None

                S = env.state()
                v_yaw = mv3(yaw_mat(S[1]).transpose(-1, -2), S[2])
                actual = (float(v_yaw[0, 0]), float(v_yaw[0, 1]), float(S[3][0, 2]))
                vis_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                mujoco.mj_kinematics(vis_model, vis_data)
                _update_velocity_figures(viewer, vel_cmd, vel_now, vel_figs, (vx, vy, wz), actual)
                viewer.sync()

                sleep_s = CONTROL_DT - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
    finally:
        keys.close()


if __name__ == "__main__":
    main()
