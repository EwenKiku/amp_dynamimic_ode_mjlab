"""Left-right (sagittal-plane) mirror of states, actions, and sim context for world-model data augmentation."""

from __future__ import annotations

import torch

from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")
_KNOWN_XI = frozenset({
    "friction", "joint_offset", "com", "com_mass", "link_mass",
    "payload", "solref", "kp", "kd", "armature", "damping",
})


class Mirror:
    def __init__(
        self,
        robot: RobotSpec,
        xi_slices: dict[str, slice],
        device: str,
        support_names: list[str] | None = None,
        link_bodies: list[str] | None = None,
    ):
        l_tok, r_tok = robot.mirror_lr

        def swap(s: str) -> str:
            if s.startswith(l_tok):
                return r_tok + s[len(l_tok) :]
            if s.startswith(r_tok):
                return l_tok + s[len(r_tok) :]
            if len(l_tok) > 2 and len(r_tok) > 2:
                return s.replace(l_tok, "\0").replace(r_tok, l_tok).replace("\0", r_tok)
            return s
        names = list(robot.joint_names)
        perm, sign = [], []
        for n in names:
            partner = swap(n)
            perm.append(names.index(partner))
            sign.append(-1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0)
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(robot.mirror_sign or sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.xi_slices = xi_slices
        unknown = set(xi_slices) - _KNOWN_XI
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"

        self.link_mass_perm: torch.Tensor | None = None
        if "link_mass" in xi_slices:
            assert link_bodies is not None and len(link_bodies) == (xi_slices["link_mass"].stop - xi_slices["link_mass"].start)
            self.link_mass_perm = torch.tensor([link_bodies.index(swap(b)) for b in link_bodies], device=device)

        self.support_perm: torch.Tensor | None = None
        if support_names is not None:
            self.support_perm = torch.tensor([support_names.index(swap(n)) for n in support_names], device=device)
        # Reflection M = diag(1, -1, 1): polar force -> (+, -, +), axial moment -> (-, +, -)
        self.wrench_sign = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], device=device)
        self.w_sign = torch.tensor([-1.0, 1.0, -1.0], device=device)
        self.g_sign = torch.tensor([1.0, -1.0, 1.0], device=device)
        self.cmd_sign = torch.tensor([1.0, -1.0, -1.0], device=device)
        self.J = len(names)

    def obs(self, o: torch.Tensor) -> torch.Tensor:
        """Differentiable sagittal mirror of locomotion obs [q_rel(J), qd(J), w_b(3), g_b(3), a_prev(J), cmd(3)]."""
        J = self.J
        q_rel = self.joints(o[..., :J])
        qd = self.joints(o[..., J : 2 * J])
        w_b = o[..., 2 * J : 2 * J + 3] * self.w_sign
        g_b = o[..., 2 * J + 3 : 2 * J + 6] * self.g_sign
        a_prev = self.joints(o[..., 2 * J + 6 : 3 * J + 6])
        cmd = o[..., 3 * J + 6 : 3 * J + 9] * self.cmd_sign
        return torch.cat((q_rel, qd, w_b, g_b, a_prev, cmd), dim=-1)

    def wrenches(self, W: torch.Tensor) -> torch.Tensor:
        assert self.support_perm is not None
        return W[..., self.support_perm, :] * self.wrench_sign

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def state(self, S):
        p, R, v, w, q, qd = S
        M = self.M
        return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        c = self.xi_slices["com"]
        out[..., c.start + 1] = -xi[..., c.start + 1]
        if "link_mass" in self.xi_slices:
            assert self.link_mass_perm is not None
            lm = self.xi_slices["link_mass"]
            out[..., lm] = xi[..., lm][..., self.link_mass_perm]
        if "payload" in self.xi_slices:
            out[..., self.xi_slices["payload"]] = xi[..., self.xi_slices["payload"]].flip(-1)
        for key in ("kp", "kd", "armature", "damping"):
            if key in self.xi_slices:
                s = self.xi_slices[key]
                out[..., s] = xi[..., s][..., self.perm]
        return out
