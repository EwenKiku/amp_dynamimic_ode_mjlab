"""Export a trained DynaMimic AMP locomotion checkpoint to ONNX + deploy YAML (with numerical checks)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "ThirdParty", "mjlab", "src"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402

import dynamimic.networks as networks  # noqa: E402
from dynamimic import build_policy_from_ckpt  # noqa: E402
from dynamimic.mdp import obs_dim  # noqa: E402
from dynamimic.networks import Policy  # noqa: E402
from dynamimic.robot import RobotSpec, get_robot  # noqa: E402


class DeployLocomotionPolicy(nn.Module):
    """Wraps the ODE locomotion Policy to accept flattened obs_hist ``[H * (3J + 9)]`` -> ``action [J]``."""

    def __init__(self, pi: Policy, hist: int, num_j: int):
        super().__init__()
        self.pi = pi
        self.H = hist
        self.J = num_j
        self.D = obs_dim(num_j)

    def forward(self, obs_hist: torch.Tensor) -> torch.Tensor:
        return self.pi(obs_hist.view(1, self.H, self.D)).reshape(self.J)


def build_deploy_yaml(model_file: str, hist: int, spec: RobotSpec) -> dict:
    m = mujoco.MjModel.from_xml_path(spec.mjcf_path)
    joints = list(spec.joint_names)
    acts = spec.robot_cfg().articulation.actuators
    gain = lambda j, attr: next(  # noqa: E731
        float(getattr(a, attr)) for a in acts if any(re.fullmatch(p, j) for p in a.target_names_expr)
    )
    return {
        "model_path": model_file,
        "robot": spec.name,
        "joint_names_simulation": joints,
        "body_names_simulation": [m.body(i).name for i in range(1, m.nbody)],
        "policy_joint_names": joints,
        "default_joint_pos": dict(zip(joints, map(float, spec.default_joint_pos_list()))),
        "action_scale": {j: float(spec.action_scale[j]) for j in joints},
        "joint_kp": {j: gain(j, "stiffness") for j in joints},
        "joint_kd": {j: gain(j, "damping") for j in joints},
        "observation": {
            "history_steps": hist,
            "obs_dim": obs_dim(spec.num_joints),
            "layout": ["joint_pos_rel(J)", "joint_vel(J)", "base_ang_vel_b(3)", "projected_gravity(3)", "last_action(J)", "cmd_vel(3)"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export trained ODE locomotion checkpoint to ONNX + deploy YAML.")
    ap.add_argument("ckpt", type=str)
    ap.add_argument("out", type=str)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    spec = get_robot(a.get("robot", "rp1"))
    pi, H = build_policy_from_ckpt(ck, spec, "cpu")
    networks.AMP_DTYPE = None
    J = spec.num_joints
    dep = DeployLocomotionPolicy(pi, H, J).eval()

    g = torch.Generator().manual_seed(0)
    x = torch.randn(H * obs_dim(J), generator=g) * 0.3
    with torch.no_grad():
        ref = pi(x.view(1, H, obs_dim(J)))[0]
        err = float((dep(x) - ref).abs().max().item())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(dep, (x,), str(out), input_names=["obs_hist"], output_names=["action"], opset_version=17, dynamo=False)
    np.savez(out.with_suffix(".check.npz"), obs_hist=x.numpy(), action=dep(x).detach().numpy())
    cfg = build_deploy_yaml(out.name, H, spec)
    out.with_suffix(".yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(
        json.dumps(
            {
                "onnx": str(out),
                "yaml": str(out.with_suffix(".yaml")),
                "robot": spec.name,
                "history": H,
                "obs_dim": obs_dim(J),
                "max_parity_err": err,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
