"""Procedural terrain builder (via ThirdParty/mjlab) and GPU differentiable HeightField.

Provides:
- ``build_terrain_entity_cfg(cfg: TerrainCfg)``: builds either a flat plane or a multi-terrain
  curriculum grid (flat, random rough, pyramid slopes, waves, small pyramid stairs).
- ``HeightField``: rasterizes the compiled MuJoCo ``"terrain"`` body into a compact GPU 2D grid
  and supports differentiable bilinear height & local slope queries via ``F.grid_sample``
  (100% ``torch.compile`` and CUDA-Graph compatible, also ready for Step 2 perceptive height scans).
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxPyramidStairsTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfWaveTerrainCfg,
    TerrainEntityCfg,
    TerrainGeneratorCfg,
)

from .config import TerrainCfg


def build_terrain_entity_cfg(cfg: TerrainCfg) -> TerrainEntityCfg:
    """Build a ``mjlab.terrains.TerrainEntityCfg`` from ``TerrainCfg``."""
    if cfg.kind == "plane":
        return TerrainEntityCfg(terrain_type="plane")

    sub_terrains = {}
    if cfg.flat_prop > 0:
        sub_terrains["flat"] = BoxFlatTerrainCfg(proportion=cfg.flat_prop)
    if cfg.rough_prop > 0:
        sub_terrains["random_rough"] = HfRandomUniformTerrainCfg(
            proportion=cfg.rough_prop,
            noise_range=cfg.rough_noise_range,
            noise_step=0.01,
            border_width=0.25,
        )
    if cfg.slope_prop > 0:
        sub_terrains["pyramid_slope"] = HfPyramidSlopedTerrainCfg(
            proportion=cfg.slope_prop * 0.5,
            slope_range=cfg.slope_range,
            platform_width=2.0,
            border_width=0.25,
        )
        sub_terrains["pyramid_slope_inv"] = HfPyramidSlopedTerrainCfg(
            proportion=cfg.slope_prop * 0.5,
            slope_range=cfg.slope_range,
            platform_width=2.0,
            border_width=0.25,
            inverted=True,
        )
    if cfg.wave_prop > 0:
        sub_terrains["wave"] = HfWaveTerrainCfg(
            proportion=cfg.wave_prop,
            amplitude_range=cfg.wave_amplitude_range,
            num_waves=4,
            border_width=0.25,
        )
    if cfg.stairs_prop > 0:
        sub_terrains["pyramid_stairs"] = BoxPyramidStairsTerrainCfg(
            proportion=cfg.stairs_prop,
            step_height_range=cfg.step_height_range,
            step_width=0.35,
            platform_width=2.5,
            border_width=0.5,
        )
    assert sub_terrains, "At least one sub-terrain proportion must be > 0 for terrain.kind='rough'"

    gen_cfg = TerrainGeneratorCfg(
        size=cfg.patch_size,
        border_width=cfg.border_width,
        num_rows=cfg.num_rows,
        num_cols=cfg.num_cols,
        sub_terrains=sub_terrains,
        curriculum=cfg.curriculum,
        add_lights=True,
    )
    return TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=gen_cfg,
        max_init_terrain_level=cfg.max_init_level if cfg.curriculum else None,
    )


class HeightField:
    """GPU-resident 2D terrain heightmap with differentiable height & slope queries."""

    def __init__(
        self,
        grid: torch.Tensor,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
    ):
        # grid shape: (1, 1, Ny, Nx) where dim 2 is y and dim 3 is x (matches F.grid_sample)
        self.grid = grid
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self._inv_x = 2.0 / max(self.x_max - self.x_min, 1e-6)
        self._inv_y = 2.0 / max(self.y_max - self.y_min, 1e-6)

    @classmethod
    def from_mj_model(
        cls,
        mj_model: mujoco.MjModel,
        device: str,
        resolution: float = 0.05,
    ) -> HeightField | None:
        """Rasterize all geoms on the ``"terrain"`` body into a GPU 2D heightmap.

        Returns ``None`` if the terrain is a pure flat ground plane at ``z == 0``.
        """
        try:
            terrain_bid = int(mj_model.body("terrain").id)
        except KeyError:
            return None

        gids = [g for g in range(mj_model.ngeom) if int(mj_model.geom_bodyid[g]) == terrain_bid]
        if not gids:
            return None
        if all(int(mj_model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE) for g in gids):
            return None

        # 1. Compute global XY bounding box across all terrain boxes & hfields
        xs_lo, xs_hi, ys_lo, ys_hi = [], [], [], []
        for g in gids:
            gtype = int(mj_model.geom_type[g])
            pos = mj_model.geom_pos[g]
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                hx, hy = float(mj_model.geom_size[g][0]), float(mj_model.geom_size[g][1])
                xs_lo.append(pos[0] - hx)
                xs_hi.append(pos[0] + hx)
                ys_lo.append(pos[1] - hy)
                ys_hi.append(pos[1] + hy)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_HFIELD):
                hid = int(mj_model.geom_dataid[g])
                hx, hy = float(mj_model.hfield_size[hid][0]), float(mj_model.hfield_size[hid][1])
                xs_lo.append(pos[0] - hx)
                xs_hi.append(pos[0] + hx)
                ys_lo.append(pos[1] - hy)
                ys_hi.append(pos[1] + hy)

        if not xs_lo:
            return None

        pad = 2.0 * resolution
        x_min, x_max = float(min(xs_lo)) - pad, float(max(xs_hi)) + pad
        y_min, y_max = float(min(ys_lo)) - pad, float(max(ys_hi)) + pad
        nx = max(int(round((x_max - x_min) / resolution)) + 1, 2)
        ny = max(int(round((y_max - y_min) / resolution)) + 1, 2)
        xs = np.linspace(x_min, x_max, nx, dtype=np.float32)
        ys = np.linspace(y_min, y_max, ny, dtype=np.float32)
        dx = (x_max - x_min) / (nx - 1)
        dy = (y_max - y_min) / (ny - 1)

        # Initialize with -inf so overlapping geoms take the highest surface; fill empty cells with 0.0
        z_map = np.full((ny, nx), -1e9, dtype=np.float32)

        for g in gids:
            gtype = int(mj_model.geom_type[g])
            pos = mj_model.geom_pos[g]
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                z_map = np.maximum(z_map, np.float32(pos[2]))
            elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                hx, hy, hz = mj_model.geom_size[g]
                ix0 = max(0, int(np.floor((pos[0] - hx - x_min) / dx)))
                ix1 = min(nx, int(np.ceil((pos[0] + hx - x_min) / dx)) + 1)
                iy0 = max(0, int(np.floor((pos[1] - hy - y_min) / dy)))
                iy1 = min(ny, int(np.ceil((pos[1] + hy - y_min) / dy)) + 1)
                if ix0 < ix1 and iy0 < iy1:
                    z_map[iy0:iy1, ix0:ix1] = np.maximum(z_map[iy0:iy1, ix0:ix1], np.float32(pos[2] + hz))
            elif gtype == int(mujoco.mjtGeom.mjGEOM_HFIELD):
                hid = int(mj_model.geom_dataid[g])
                nrow = int(mj_model.hfield_nrow[hid])
                ncol = int(mj_model.hfield_ncol[hid])
                adr = int(mj_model.hfield_adr[hid])
                hx, hy, hz_elev, _ = mj_model.hfield_size[hid]
                hf = mj_model.hfield_data[adr : adr + nrow * ncol].reshape(nrow, ncol)

                ix0 = max(0, int(np.floor((pos[0] - hx - x_min) / dx)))
                ix1 = min(nx, int(np.ceil((pos[0] + hx - x_min) / dx)) + 1)
                iy0 = max(0, int(np.floor((pos[1] - hy - y_min) / dy)))
                iy1 = min(ny, int(np.ceil((pos[1] + hy - y_min) / dy)) + 1)
                if ix0 >= ix1 or iy0 >= iy1:
                    continue

                # Map world cell centers into [0, ncol-1] x [0, nrow-1] (MuJoCo hfield row=y, col=x)
                u = np.clip((xs[ix0:ix1] - (pos[0] - hx)) / max(2.0 * hx, 1e-6), 0.0, 1.0) * (ncol - 1)
                v = np.clip((ys[iy0:iy1] - (pos[1] - hy)) / max(2.0 * hy, 1e-6), 0.0, 1.0) * (nrow - 1)
                u0 = np.floor(u).astype(np.int32)
                v0 = np.floor(v).astype(np.int32)
                u1 = np.minimum(u0 + 1, ncol - 1)
                v1 = np.minimum(v0 + 1, nrow - 1)
                du = (u - u0)[None, :]
                dv = (v - v0)[:, None]
                h00 = hf[v0[:, None], u0[None, :]]
                h01 = hf[v0[:, None], u1[None, :]]
                h10 = hf[v1[:, None], u0[None, :]]
                h11 = hf[v1[:, None], u1[None, :]]
                h_interp = (1 - dv) * ((1 - du) * h00 + du * h01) + dv * ((1 - du) * h10 + du * h11)
                z_patch = np.float32(pos[2]) + h_interp.astype(np.float32) * np.float32(hz_elev)
                z_map[iy0:iy1, ix0:ix1] = np.maximum(z_map[iy0:iy1, ix0:ix1], z_patch)

        z_map = np.where(z_map < -1e8, 0.0, z_map)
        grid = torch.from_numpy(z_map).to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        return cls(grid, x_min, x_max, y_min, y_max)

    def query_height(self, xy: torch.Tensor) -> torch.Tensor:
        """Differentiable ground height ``h(x, y)`` for arbitrary shape ``(..., 2) -> (...)``."""
        orig_shape = xy.shape[:-1]
        xy_flat = xy.reshape(-1, 2)
        gx = (xy_flat[:, 0] - self.x_min) * self._inv_x - 1.0
        gy = (xy_flat[:, 1] - self.y_min) * self._inv_y - 1.0
        sample_grid = torch.stack((gx, gy), dim=-1).view(1, 1, -1, 2)
        h = F.grid_sample(self.grid, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
        return h.view(orig_shape)

    def query_height_and_slope(
        self, xy: torch.Tensor, delta: float = 0.05
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable ``(height (...), slope_xy (..., 2))`` via central differences."""
        h = self.query_height(xy)
        dx = xy.new_tensor((delta, 0.0))
        dy = xy.new_tensor((0.0, delta))
        sx = (self.query_height(xy + dx) - self.query_height(xy - dx)) / (2.0 * delta)
        sy = (self.query_height(xy + dy) - self.query_height(xy - dy)) / (2.0 * delta)
        return h, torch.stack((sx, sy), dim=-1)
