"""Fixed-size GPU replay buffer laid out as (time, env), capturable in CUDA graphs."""

from __future__ import annotations

import torch

from .mdp import state_dim


def fields(num_j: int, xi_dim: int, num_support: int = 0, disc_dim: int = 0) -> dict[str, tuple]:
    f: dict[str, tuple] = {
        "s": (state_dim(num_j), torch.float32),
        "s1": (state_dim(num_j), torch.float32),
        "a": (num_j, torch.float32),
        "a_prev": (num_j, torch.float32),
        "cmd": (3, torch.float32),
        "xi": (xi_dim, torch.float16),
        "r": ((), torch.float32),
        "ep_step": ((), torch.int32),
        "done": ((), torch.bool),
        "cut": ((), torch.bool),
        "skip_disc": ((), torch.bool),
    }
    if num_support > 0:
        f["w"] = ((4, num_support, 6), torch.float16)
    if disc_dim > 0:
        f["disc_f1"] = (disc_dim, torch.float16)
    return f


class ReplayBuffer:
    def __init__(
        self,
        T: int,
        N: int,
        device: str,
        num_j: int,
        xi_dim: int,
        num_support: int = 0,
        disc_dim: int = 0,
    ):
        self.T, self.N, self.device = T, N, device
        self.disc_dim = disc_dim
        self.fields = fields(num_j, xi_dim, num_support=num_support, disc_dim=disc_dim)
        self.data = {}
        for k, (shape, dt) in self.fields.items():
            shp = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)
        self.ptr, self.size = 0, 0
        self.ptr_t = torch.zeros((), dtype=torch.long, device=device)
        self.size_t = torch.zeros((), dtype=torch.long, device=device)

    def _randint(self, n: torch.Tensor, B: int) -> torch.Tensor:
        return torch.minimum((torch.rand(B, device=self.device) * n).long(), n - 1)

    def add_device(self, tr: dict) -> None:
        """Write one vectorized transition at device pointer ``ptr_t`` (CUDA-graph capturable)."""
        row = self.ptr_t.view(1)
        for k in self.fields:
            self.data[k].index_copy_(0, row, tr[k].unsqueeze(0).to(self.data[k].dtype))
        self.ptr_t.copy_((self.ptr_t + 1) % self.T)
        self.size_t.copy_(torch.clamp(self.size_t + 1, max=self.T))

    def advance_host(self) -> None:
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        return (self.ptr_t - self.size_t + age) % self.T

    def sample_windows(self, B: int, k: int) -> dict[str, torch.Tensor]:
        """Sample k-step contiguous windows; returns (B, k, ...) tensors and continuity mask (B, k)."""
        t0 = self._randint(self.size_t - k + 1, B)
        env = torch.randint(0, self.N, (B,), device=self.device)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        keys = ("s", "s1", "a", "a_prev", "xi", "cut")
        out = {key: self.data[key][rows, e] for key in keys}
        out["xi"] = out["xi"].float()
        if "w" in self.fields:
            out["w"] = self.data["w"][rows, e].float()
        d = out["cut"].float()
        out["mask"] = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        return out

    def sample_starts(self, B: int, hist: int, disc_hist: int = 0):
        """Sample imagination start points and their observation/discriminator history (oldest first)."""
        age = self._randint(self.size_t, B)
        env = torch.randint(0, self.N, (B,), device=self.device)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()

        def _gather_back(length: int):
            back = torch.arange(length - 1, -1, -1, device=self.device)
            back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
            back = torch.minimum(back, age.unsqueeze(-1))
            hrows = self._row(age.unsqueeze(-1) - back)
            henv = env.unsqueeze(-1).expand_as(hrows)
            return hrows, henv

        hrows, henv = _gather_back(hist)
        start = {k: self.data[k][row, env] for k in ("s", "a_prev", "xi", "cmd", "skip_disc")}
        start["xi"] = start["xi"].float()
        start["age"], start["env"] = age, env
        hist_d = {k: self.data[k][hrows, henv] for k in ("s", "a_prev", "xi", "cmd")}
        hist_d["xi"] = hist_d["xi"].float()
        if disc_hist > 0:
            # Pre-start discriminator history: previous transitions' post-step features disc_f1[age - 1..disc_hist]
            back = torch.arange(disc_hist, 0, -1, device=self.device)
            back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
            back = torch.minimum(back, age.unsqueeze(-1))
            drows = self._row(age.unsqueeze(-1) - back)
            denv = env.unsqueeze(-1).expand_as(drows)
            if "disc_f1" in self.fields:
                hist_d["disc_f"] = self.data["disc_f1"][drows, denv].float()
            else:
                hist_d["disc_s"] = self.data["s"][drows, denv]
        return start, hist_d

    def sample_disc_windows(
        self,
        B: int,
        disc_steps: int,
        disc_stride: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample strided real-policy discriminator windows ``(B, S, disc_dim)`` ending at ``disc_f1`` (terminal state).

        Returns ``(disc_obs, cmd, valid_mask)`` where ``valid_mask`` excludes standing/transition frames.
        """
        age = self._randint(self.size_t, B)
        env = torch.randint(0, self.N, (B,), device=self.device)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()

        # Offsets relative to `age` (where disc_f1 is the post-step/terminal state at t+1):
        # [12, 9, 6, 3, 0] steps back in disc_f1, clamped to episode start.
        back = torch.arange(disc_steps - 1, -1, -1, device=self.device) * disc_stride
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, age.unsqueeze(-1))
        rows = self._row(age.unsqueeze(-1) - back)
        envs = env.unsqueeze(-1).expand_as(rows)
        if "disc_f1" in self.fields:
            out = self.data["disc_f1"][rows, envs].float()
        else:
            out = self.data["s1"][rows, envs]
        cmd = self.data["cmd"][row, env]
        valid = ~self.data["skip_disc"][row, env]
        return out, cmd, valid

    def forward_from(self, age: torch.Tensor, env: torch.Tensor, k: int, keys: tuple[str, ...]):
        """Fetch the k recorded transitions following (age, env) and a boolean mask for full windows."""
        ages = age.unsqueeze(0) + torch.arange(k, device=self.device).unsqueeze(-1)
        rows = self._row(torch.minimum(ages, self.size_t - 1))
        e = env.unsqueeze(0).expand_as(rows)
        return {key: self.data[key][rows, e] for key in keys}, ages[-1] < self.size_t
