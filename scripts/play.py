"""Play back or batch-evaluate a trained DynaMimic AMP locomotion checkpoint.

Examples:
    # Interactive MuJoCo playback at fixed velocity command
    python scripts/play.py --ckpt logs/rp1_amp_dynamimic/ckpt_008000.pt --vx 1.0 --loop

    # Headless batch GPU evaluation across omnidirectional velocity commands
    python scripts/play.py --ckpt logs/rp1_amp_dynamimic/ckpt_008000.pt --eval --out eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ThirdParty", "mjlab", "src"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import torch  # noqa: E402

from dynamimic import (  # noqa: E402
    DynaMimicRunner,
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
from tasks import load_task_cfg  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Play or evaluate a trained DynaMimic AMP locomotion policy.")
    p.add_argument("task", nargs="?", default=None, help="optional task ID (e.g. RP1-AMP-Flat, RP1-AMP-Rough)")
    p.add_argument("--ckpt", type=str, required=True, help="checkpoint .pt file")
    p.add_argument("--robot", type=str, default=None, help="override robot name (defaults to checkpoint's robot)")
    p.add_argument("--eval", action="store_true", help="batch-evaluate omnidirectional velocity tracking on GPU")
    p.add_argument("--num_envs", type=int, default=64, help="number of parallel envs for --eval")
    p.add_argument("--steps", type=int, default=1000, help="rollout steps per episode")
    p.add_argument("--out", type=str, default=None, help="with --eval: save JSON metrics to this file")
    p.add_argument("--vx", type=float, default=0.8, help="forward velocity command (m/s)")
    p.add_argument("--vy", type=float, default=0.0, help="lateral velocity command (m/s)")
    p.add_argument("--wz", type=float, default=0.0, help="yaw rate command (rad/s)")
    p.add_argument("--viewer", type=str, default="native", choices=("native", "none"))
    p.add_argument("--loop", action="store_true", help="loop playback continuously in viewer mode")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (1.0 = real-time 50 Hz)")
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


@torch.no_grad()
def play_locomotion(
    args: argparse.Namespace,
    ck: dict,
    robot_name: str,
    terrain_cfg: TerrainCfg = TerrainCfg(kind="plane"),
    sim_cfg: SimCfg = SimCfg(),
) -> None:
    dev = args.device
    robot = get_robot(robot_name)
    kin = Kinematics(robot, dev)
    mdp = MDP(
        kin, robot, torch.tensor(robot.default_joint_pos_list(), device=dev),
        XiLayout(robot, dev).dim, ObservationCfg(enable_corruption=False, height_scan=ckpt_height_scan_cfg(ck)),
    )
    pi, Hh = build_policy_from_ckpt(ck, robot, dev)

    env = LocomotionSim(make_sim(sim_cfg), 1, robot, mdp, dev, terrain_cfg=terrain_cfg, eval_mode=True)
    env.set_command(args.vx, args.vy, args.wz)
    env_ids = torch.zeros(1, dtype=torch.long, device=dev)

    vis_model = env.sim.mj_model
    vis_data = mujoco.MjData(vis_model)

    def sync_viewer(viewer) -> None:
        vis_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_kinematics(vis_model, vis_data)
        viewer.sync()

    def run_episode(viewer=None) -> tuple[float, int, bool]:
        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(env_ids)
        env.set_command(args.vx, args.vy, args.wz)
        hist = None
        ret, steps = 0.0, 0
        if viewer is not None:
            sync_viewer(viewer)
        while steps < args.steps and not bool(env.done_eval.all()):
            if viewer is not None and not viewer.is_running():
                break
            t0 = time.perf_counter()
            o = env.observe()
            hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            a = pi(hist, scan=env.observe_scan())
            out = env.step_eval(a)
            ret += float(out["r"].item())
            steps += 1
            if viewer is not None:
                sync_viewer(viewer)
                sleep_s = CONTROL_DT / max(args.speed, 1e-3) - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        return ret, steps, bool(env.failed_eval.item())

    print(
        f"Playing {robot_name} | cmd=({args.vx:+.2f}, {args.vy:+.2f}, {args.wz:+.2f}) | steps={args.steps}",
        flush=True,
    )
    if args.viewer == "native":
        from mujoco import viewer as mj_viewer

        with mj_viewer.launch_passive(vis_model, vis_data) as viewer:
            while viewer.is_running():
                ret, steps, failed = run_episode(viewer)
                print(f"  finished: steps={steps}/{args.steps}, return={ret:.3f}, failed={failed}", flush=True)
                if not args.loop:
                    break
    else:
        ret, steps, failed = run_episode(None)
        print(json.dumps({"steps": steps, "return": round(ret, 4), "failed": failed}, indent=2))


def main() -> None:
    args = parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    task_env = load_task_cfg(args.task).env if args.task else None
    robot_name = args.robot or (task_env.robot if task_env is not None else ckpt_robot_name(ck))
    terrain_cfg = task_env.terrain if task_env is not None else TerrainCfg(kind="plane")
    sim_cfg = task_env.sim if task_env is not None else SimCfg()

    if args.eval:
        res = DynaMimicRunner.evaluate_checkpoint(
            args.ckpt,
            robot_name=robot_name,
            num_envs=args.num_envs,
            steps=args.steps,
            device=args.device,
        )
        print(json.dumps(res, indent=2))
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as fp:
                json.dump(res, fp, indent=2)
        return

    play_locomotion(args, ck, robot_name, terrain_cfg=terrain_cfg, sim_cfg=sim_cfg)


if __name__ == "__main__":
    main()
