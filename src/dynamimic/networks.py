"""DynaMimic physics-informed world model, ODE action-dynamics Policy, and Critic."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamics import RigidBodyDynamics
from .mdp import inv_dim, invariant_features
from .rotations import mm3, mv3, so3_log, yaw_mat

# bf16 autocast for MLP matmuls only (state integration, FK, and rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated without gradients and frozen after ``max_count``."""

    no_sync: bool = False

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        if not RunningNorm.no_sync and self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        if RunningNorm.no_sync:
            finite = torch.isfinite(mean).all() & torch.isfinite(var).all()
            live = (self.count < self.max_count) & finite
            self.mean.copy_(torch.where(live, mean, self.mean))
            self.var.copy_(torch.where(live, var, self.var))
            self.count.copy_(torch.where(live, tot, self.count))
        else:
            if torch.isfinite(mean).all() and torch.isfinite(var).all():
                self.mean.copy_(mean)
                self.var.copy_(var)
                self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


class DynaMimicWorldModel(nn.Module):
    """Physics-informed world model (DynaMimic Sec. 3.2).

    Predicts sub-step contact wrenches ``W_t (4, |C|, 6)`` constrained to unilateral
    normal loads, friction cones, and link-specific moment bounds (Eq. 3), plus a
    generalized residual force ``tau_res (6 + J)``, then integrates the next state
    analytically via differentiable Lagrangian forward dynamics (Eq. 4-5).
    """

    WRENCH_MOMENT_SCALE = 0.1  # l_0 = 0.1 m in DynaMimic Eq. (7)
    RES_SCALE = 5.0  # numerical scale for tau_res regularization (Sec. 3.2)

    def __init__(
        self,
        dyn: RigidBodyDynamics,
        xi_dim: int,
        use_prev_action: bool = True,
        hidden: tuple[int, ...] = (1024, 1024, 1024),
        dt: float = 0.02,
        heightfield=None,
    ):
        super().__init__()
        self.dyn = dyn
        self.num_j = dyn.J
        self.num_support = dyn.num_support
        self.use_prev_action = use_prev_action
        self.dt = dt
        self.heightfield = heightfield
        link_feat_dim = 11 if heightfield is not None else 7
        self.in_dim = inv_dim(self.num_j) + self.num_j * (2 if use_prev_action else 1) + xi_dim + self.num_support * link_feat_dim
        self.wrench_dim = 4 * self.num_support * 6
        self.res_dim = dyn.nv
        self.out_dim = self.wrench_dim + self.res_dim
        self.net = mlp(self.in_dim, list(hidden), self.out_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.inc_norm = RunningNorm(3 + 3 + 3 + 3 + self.num_j + self.num_j, eps=1e-4)
        self.register_buffer("support_levers", dyn.support_levers.clone())

    def inputs(self, S, a: torch.Tensor, a_prev: torch.Tensor, xi_n: torch.Tensor) -> torch.Tensor:
        """Heading-invariant state + action + context + per-candidate-link kinematics (Eq. 2)."""
        p, R = S[0], S[1]
        Ht = yaw_mat(R).transpose(-1, -2)
        link_p, link_v = self.dyn.support_kinematics(S)
        link_rel_p = mv3(Ht.unsqueeze(-3), link_p - p.unsqueeze(-2))
        link_rel_v = mv3(Ht.unsqueeze(-3), link_v)
        if self.heightfield is None:
            inv = invariant_features(S)
            link_feat = torch.cat((link_p[..., 2:3], link_rel_p, link_rel_v), -1).flatten(-2)
        else:
            base_h = self.heightfield.query_height(p[..., :2])
            inv = invariant_features(S, ground_z=base_h)
            link_h, link_slope = self.heightfield.query_height_and_slope(link_p[..., :2])
            link_z_rel = link_p[..., 2:3] - link_h.unsqueeze(-1)
            # Fore/aft (+8cm / -8cm along heading) ground clearance for stair edges & stepping stones
            hx = yaw_mat(R)[..., :2, 0].unsqueeze(-2)  # (..., 1, 2)
            xy_fb = torch.stack((link_p[..., :2] + 0.08 * hx, link_p[..., :2] - 0.08 * hx), dim=-2)
            h_fb = self.heightfield.query_height(xy_fb)  # (..., |C|, 2)
            link_z_fb = link_p[..., 2:3] - h_fb
            slope_3 = torch.cat((link_slope, torch.zeros_like(link_h).unsqueeze(-1)), dim=-1)
            link_slope_h = mv3(Ht.unsqueeze(-3), slope_3)[..., :2]
            link_feat = torch.cat((link_z_rel, link_z_fb, link_slope_h, link_rel_p, link_rel_v), -1).flatten(-2)
        if self.use_prev_action:
            return torch.cat((inv, a, a_prev, xi_n, link_feat), -1)
        return torch.cat((inv, a, xi_n, link_feat), -1)

    def predict_forces(
        self, S, a: torch.Tensor, a_prev: torch.Tensor, xi: torch.Tensor, xi_n: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict world-frame contact wrenches ``(B, 4, |C|, 6)`` and residual ``(B, 6 + J)``."""
        raw = run_mlp(self.net, self.in_norm(self.inputs(S, a, a_prev, xi_n)))
        raw_w = raw[..., : self.wrench_dim].unflatten(-1, (4, self.num_support, 6))
        tau_res_head = raw[..., self.wrench_dim :]

        u_z = raw_w[..., 0:1]
        u_xy = raw_w[..., 1:3]
        u_n = raw_w[..., 3:6]

        # Structured physical constraints in base heading frame (Eq. 3)
        mg = self.dyn.total_weight(xi)[..., None, None]  # (B, 1, 1, 1)
        mu = xi[..., self.dyn.xi_slices["friction"]][..., None, None].clamp(min=0.05)  # (B, 1, 1, 1)
        ell = self.support_levers.view(*([1] * (u_z.dim() - 2)), self.num_support, 1)  # (1, 1, |C|, 1)

        Fz = mg * F.softplus(u_z.clamp(-20.0, 12.0) - 2.0)
        rho = torch.linalg.norm(u_xy, dim=-1, keepdim=True).clamp(min=1e-6)
        Fxy = mu * Fz * (torch.tanh(rho) / rho) * u_xy
        F_head = torch.cat((Fxy, Fz), -1)

        n_scale = torch.cat((ell.expand_as(mu * ell), ell.expand_as(mu * ell), mu * ell), -1)
        n_head = Fz * n_scale * torch.tanh(u_n)

        # Bound residual generalized force against OOD blowup (linear in normal O(10) range)
        tau_res_head = 300.0 * torch.tanh(tau_res_head / 300.0)

        # Rotate heading-frame wrenches & base residual to world coordinates (SE(2) equivariant)
        H = yaw_mat(S[1])
        H_w = H.unsqueeze(-3).unsqueeze(-3)
        F_world = mv3(H_w, F_head)
        n_world = mv3(H_w, n_head)
        W_world = torch.cat((F_world, n_world), -1)
        tau_res_world = torch.cat(
            (mv3(H, tau_res_head[..., 0:3]), mv3(H, tau_res_head[..., 3:6]), tau_res_head[..., 6:]), -1
        )
        return W_world, tau_res_world

    def step_with_forces(self, S, a: torch.Tensor, a_prev: torch.Tensor, xi: torch.Tensor, xi_n: torch.Tensor):
        """Predict forces and advance state by one control step; returns ``(S1, W_world, tau_res)``."""
        W_world, tau_res = self.predict_forces(S, a, a_prev, xi, xi_n)
        S1 = self.dyn.integrate_step(S, a, xi, W_world, tau_res, dt=self.dt)
        return S1, W_world, tau_res

    def step(self, S, a: torch.Tensor, a_prev: torch.Tensor, xi_n: torch.Tensor, xi: torch.Tensor):
        S1, _, _ = self.step_with_forces(S, a, a_prev, xi, xi_n)
        return S1

    def wrench_loss(self, W_pred: torch.Tensor, W_star_norm: torch.Tensor) -> torch.Tensor:
        """Per-transition normalized contact wrench MSE (DynaMimic Eq. 7).

        ``W_star_norm`` is stored in the replay buffer pre-normalized as
        ``[F_star / (m*g), n_b_star / (m*g*l_0)]``.
        """
        mg = self.dyn.weight
        F_pred_n = W_pred[..., :3] / mg
        n_pred_n = W_pred[..., 3:] / (mg * self.WRENCH_MOMENT_SCALE)
        err_f = ((F_pred_n - W_star_norm[..., :3]) ** 2).sum(-1)
        err_n = ((n_pred_n - W_star_norm[..., 3:]) ** 2).sum(-1)
        return (err_f + err_n).mean((-1, -2))

    def residual_loss(self, tau_res: torch.Tensor) -> torch.Tensor:
        """Per-transition generalized residual L2 regularization (DynaMimic Sec. 3.2)."""
        return ((tau_res / self.RES_SCALE) ** 2).mean(-1)

    @staticmethod
    def state_error(S_hat, S) -> torch.Tensor:
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), ph - p),
                so3_log(mm3(Rt, Rh)),
                mv3(Rt, vh - v),
                mv3(Rt, wh - w),
                qh - q,
                qdh - qd,
            ),
            -1,
        )

    @staticmethod
    def increments(S, S1) -> torch.Tensor:
        return DynaMimicWorldModel.state_error(S1, S)


class _MHA(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, y, causal: bool = False):
        B, n, d = x.shape
        sp = lambda t: t.view(B, -1, self.h, d // self.h).transpose(1, 2)  # noqa: E731
        out = nn.functional.scaled_dot_product_attention(sp(self.q(x)), sp(self.k(y)), sp(self.v(y)), is_causal=causal)
        return self.o(out.transpose(1, 2).reshape(B, n, d))


def _sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(0, d, 2, dtype=torch.float32)
    ang = pos / 10000 ** (i / d)
    return torch.stack((ang.sin(), ang.cos()), -1).flatten(1)


class XAttnEncoder(nn.Module):
    """Dynamics-conditioned cross-attention encoder: causal history Transformer querying K goal frames."""

    def __init__(self, obs_dim: int, frame_dim: int, K: int, hist: int, d: int = 128, heads: int = 4):
        super().__init__()
        self.K = K
        self.obs_in = mlp(obs_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_h", _sinusoid(hist, d))
        self.ln_h1, self.sa = nn.LayerNorm(d), _MHA(d, heads)
        self.ln_h2, self.ff_h = nn.LayerNorm(d), mlp(d, [2 * d], d, act=nn.SiLU)
        self.q_mlp = mlp(d, [d], d, act=nn.SiLU)
        self.cmd = mlp(frame_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_c", _sinusoid(K, d))
        self.ln_q, self.xa = nn.LayerNorm(d), _MHA(d, heads)
        self.ln_s, self.ff = nn.LayerNorm(d), mlp(d, [2 * d], d, act=nn.SiLU)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, o_n: torch.Tensor, g_n: torch.Tensor) -> torch.Tensor:
        x = self.obs_in(o_n) + self.pos_h
        x = x + self.sa(self.ln_h1(x), self.ln_h1(x), causal=True)
        x = x + self.ff_h(self.ln_h2(x))
        q = self.q_mlp(x[:, -1:])
        Z = self.cmd(g_n.unflatten(-1, (self.K, -1))) + self.pos_c
        s = q + self.xa(self.ln_q(q), Z)
        s = s + self.ff(self.ln_s(s))
        return self.ln_out(s).squeeze(1)


class ScanEncoder(nn.Module):
    """Encode flattened 2D local heightmap scans into a compact latent via MLP or lightweight 2D CNN."""

    def __init__(
        self,
        scan_dim: int,
        out_dim: int = 64,
        hidden: tuple[int, ...] = (128,),
        encoder_type: str = "mlp",
        grid_shape: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.encoder_type = encoder_type
        if encoder_type == "cnn":
            assert grid_shape is not None and grid_shape[0] * grid_shape[1] == scan_dim, (
                f"CNN ScanEncoder requires grid_shape matching scan_dim={scan_dim}, got {grid_shape}"
            )
            self.nx, self.ny = grid_shape
            self.conv = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
            )
            with torch.no_grad():
                c_out = self.conv(torch.zeros(1, 1, self.nx, self.ny)).numel()
            self.proj = nn.Sequential(nn.Linear(c_out, out_dim), nn.LayerNorm(out_dim), nn.SiLU())
            self.mlp_net = None
        else:
            self.conv = None
            self.proj = None
            self.mlp_net = mlp(scan_dim, list(hidden), out_dim, act=nn.SiLU, layer_norm=True)

    def forward(self, scan_n: torch.Tensor) -> torch.Tensor:
        if self.mlp_net is not None:
            return run_mlp(self.mlp_net, scan_n)
        lead = scan_n.shape[:-1]
        x = scan_n.reshape(-1, 1, self.nx, self.ny)
        if AMP_DTYPE is not None and x.is_cuda:
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                y = self.proj(self.conv(x).flatten(1))
            return y.float().view(*lead, -1)
        return self.proj(self.conv(x).flatten(1)).view(*lead, -1)


class Policy(nn.Module):
    """Deterministic joint-interface ODE locomotion policy:

        dv = clamp(dec(o_{t-H+1:t}), -ode_delta_bound, ode_delta_bound)
        a_t = clamp(a_{t-1} + dv, act_lo, act_hi)
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hist: int = 5,
        dec_hidden: tuple[int, ...] = (512, 256, 128),
        ode_delta_bound: float = 1.62,
        act_lo: torch.Tensor | list[float] | None = None,
        act_hi: torch.Tensor | list[float] | None = None,
        scan_dim: int = 0,
        scan_hidden: tuple[int, ...] = (128,),
        scan_out_dim: int = 64,
        scan_encoder_type: str = "mlp",
        scan_shape: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.hist = hist
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.scan_dim = int(scan_dim)
        self.ode_delta_bound = float(ode_delta_bound)
        lo = torch.full((act_dim,), -20.0, dtype=torch.float32) if act_lo is None else torch.as_tensor(act_lo, dtype=torch.float32).clone()
        hi = torch.full((act_dim,), 20.0, dtype=torch.float32) if act_hi is None else torch.as_tensor(act_hi, dtype=torch.float32).clone()
        self.register_buffer("act_lo", lo)
        self.register_buffer("act_hi", hi)
        if self.scan_dim > 0:
            self.scan_norm = RunningNorm(self.scan_dim)
            self.scan_enc = ScanEncoder(
                self.scan_dim,
                out_dim=scan_out_dim,
                hidden=scan_hidden,
                encoder_type=scan_encoder_type,
                grid_shape=scan_shape,
            )
            dec_in = obs_dim * hist + scan_out_dim
        else:
            self.scan_norm = None
            self.scan_enc = None
            dec_in = obs_dim * hist
        self.dec = mlp(dec_in, list(dec_hidden), act_dim)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)

    def forward(
        self,
        obs_hist: torch.Tensor,
        a_prev: torch.Tensor | None = None,
        scan: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feat = self.obs_norm(obs_hist).flatten(-2)
        if self.scan_enc is not None:
            assert scan is not None, "Perceptive Policy requires `scan` input when scan_dim > 0"
            z_scan = self.scan_enc(self.scan_norm(scan))
            feat = torch.cat((feat, z_scan), dim=-1)
        out = run_mlp(self.dec, feat)
        if a_prev is None:
            J = out.shape[-1]
            # obs layout: [q - default_q - dq0 (J), qd (J), w_b (3), g_b (3), a_prev (J), cmd (3)]
            a_prev = obs_hist[..., -1, 2 * J + 6 : 3 * J + 6]
        if self.ode_delta_bound > 0:
            out = torch.clamp(out, -self.ode_delta_bound, self.ode_delta_bound)
        return torch.maximum(torch.minimum(a_prev + out, self.act_hi), self.act_lo)


class Critic(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: tuple[int, ...] = (512, 256, 128),
        scan_dim: int = 0,
        scan_hidden: tuple[int, ...] = (128,),
        scan_out_dim: int = 64,
        scan_encoder_type: str = "mlp",
        scan_shape: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.scan_dim = int(scan_dim)
        base_dim = in_dim - self.scan_dim
        self.norm = RunningNorm(base_dim)
        if self.scan_dim > 0:
            self.scan_norm = RunningNorm(self.scan_dim)
            self.scan_enc = ScanEncoder(
                self.scan_dim,
                out_dim=scan_out_dim,
                hidden=scan_hidden,
                encoder_type=scan_encoder_type,
                grid_shape=scan_shape,
            )
            net_in = base_dim + scan_out_dim
        else:
            self.scan_norm = None
            self.scan_enc = None
            net_in = base_dim
        self.net = mlp(net_in, list(hidden), 1)

    def update_norm(self, x: torch.Tensor) -> None:
        if self.scan_enc is not None:
            self.norm.update(x[..., : -self.scan_dim])
            self.scan_norm.update(x[..., -self.scan_dim :])
        else:
            self.norm.update(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scan_enc is not None:
            base_x = x[..., : -self.scan_dim]
            scan_x = x[..., -self.scan_dim :]
            z_scan = self.scan_enc(self.scan_norm(scan_x))
            feat = torch.cat((self.norm(base_x), z_scan), dim=-1)
        else:
            feat = self.norm(x)
        return run_mlp(self.net, feat).squeeze(-1)
