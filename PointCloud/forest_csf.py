"""Pure-NumPy Cloth Simulation Filter (CSF) for standalone ground extraction.

Inspired by Zhang et al. (2016) and the GoSLAM forestry workflow defaults,
allowing LAS/LAZ forestry parameter extraction without external CloudCompare.
"""
from __future__ import annotations

import math
import numpy as np


TERRAIN_RIGIDNESS = {
    "FLAT": 3,
    "RELIEF": 2,
    "SLOPE": 1,
}

_CHUNK = 400_000
_MAX_GRID_CELLS = 4_000_000


def _bilinear_height(x: np.ndarray, y: np.ndarray, x0: float, y0: float, res: float, grid: np.ndarray) -> np.ndarray:
    ny, nx = grid.shape
    gx = (x - x0) / res
    gy = (y - y0) / res
    if nx == 1 or ny == 1:
        ix = np.clip(np.rint(gx).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.rint(gy).astype(np.int64), 0, ny - 1)
        return grid[iy, ix]
    ix = np.clip(np.floor(gx).astype(np.int64), 0, nx - 2)
    iy = np.clip(np.floor(gy).astype(np.int64), 0, ny - 2)
    fx = np.clip(gx - ix, 0.0, 1.0)
    fy = np.clip(gy - iy, 0.0, 1.0)
    h00 = grid[iy, ix]
    h10 = grid[iy, ix + 1]
    h01 = grid[iy + 1, ix]
    h11 = grid[iy + 1, ix + 1]
    top = h00 * (1.0 - fx) + h10 * fx
    bot = h01 * (1.0 - fx) + h11 * fx
    return top * (1.0 - fy) + bot * fy


def csf_ground_filter(
    xyz,
    resolution: float = 0.5,
    threshold: float = 0.3,
    iterations: int = 500,
    terrain: str = "FLAT",
    check=lambda: None,
) -> tuple[np.ndarray, dict]:
    """Classify ground returns via inverted-cloth simulation on a regular XY grid.

    Operates in chunks over `xyz` (supports numpy arrays and memmaps) so
    10M+ point clouds stay fast and memory-bounded.
    """
    n = len(xyz)
    if n < 3:
        return np.zeros(n, dtype=bool), {"resolution": float(resolution), "ground_points": 0}
    rigidness = TERRAIN_RIGIDNESS.get(str(terrain).upper(), 3)

    # Pass 1: find XY/Z bounds in chunks.
    x0 = y0 = z_min = np.inf
    x1 = y1 = z_max = -np.inf
    for start in range(0, n, _CHUNK):
        check()
        p = xyz[start:start + _CHUNK]
        x0 = min(x0, float(p[:, 0].min()))
        x1 = max(x1, float(p[:, 0].max()))
        y0 = min(y0, float(p[:, 1].min()))
        y1 = max(y1, float(p[:, 1].max()))
        z_min = min(z_min, float(p[:, 2].min()))
        z_max = max(z_max, float(p[:, 2].max()))

    res = max(0.1, float(resolution))
    span_x = max(res, x1 - x0)
    span_y = max(res, y1 - y0)
    nx = int(math.ceil(span_x / res)) + 1
    ny = int(math.ceil(span_y / res)) + 1
    if nx * ny > _MAX_GRID_CELLS:
        scale = math.sqrt((nx * ny) / _MAX_GRID_CELLS)
        res = res * scale
        nx = int(math.ceil(span_x / res)) + 1
        ny = int(math.ceil(span_y / res)) + 1

    # Pass 2: per-cell minimum elevation collision surface.
    zmin_flat = np.full(nx * ny, np.inf, dtype=np.float64)
    for start in range(0, n, _CHUNK):
        check()
        p = xyz[start:start + _CHUNK]
        ix = np.clip(((p[:, 0] - x0) / res).astype(np.int64), 0, nx - 1)
        iy = np.clip(((p[:, 1] - y0) / res).astype(np.int64), 0, ny - 1)
        np.minimum.at(zmin_flat, iy * nx + ix, p[:, 2])

    valid_grid = np.isfinite(zmin_flat).reshape(ny, nx)
    surf = np.where(valid_grid, zmin_flat.reshape(ny, nx), np.nan)

    # Fill empty cells from neighbors so cloth springs never propagate NaN.
    for _ in range(6):
        nan_mask = ~np.isfinite(surf)
        if not nan_mask.any():
            break
        pad = np.pad(surf, 1, mode="edge")
        neighbors = np.stack([
            pad[0:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, 0:-2], pad[1:-1, 2:],
            pad[0:-2, 0:-2], pad[0:-2, 2:], pad[2:, 0:-2], pad[2:, 2:],
        ])
        finite = np.isfinite(neighbors)
        counts = finite.sum(axis=0)
        sums = np.where(finite, neighbors, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            filled = np.where(counts > 0, sums / counts, np.nan)
        surf = np.where(nan_mask, filled, surf)
    surf = np.where(np.isfinite(surf), surf, z_max)

    cloth = np.full((ny, nx), z_max, dtype=np.float64)
    rigid = np.zeros((ny, nx), dtype=bool)
    z_bot = float(np.nanmin(surf)) if np.isfinite(surf).any() else z_min
    descent = max(1e-3, z_max - z_bot)
    iters = max(10, int(iterations))
    step = max(res * 0.02, descent / iters * 1.25)
    stiff = 0.5 * min(1.0, rigidness / 3.0)

    for it in range(iters):
        if it % 25 == 0:
            check()
        prev = cloth.copy()
        cloth = np.where(rigid, cloth, cloth - step)
        hit = (~rigid) & (cloth <= surf)
        cloth[hit] = surf[hit]
        rigid[hit] = True

        pad = np.pad(cloth, 1, mode="edge")
        avg = 0.25 * (pad[0:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, 0:-2] + pad[1:-1, 2:])
        movable = ~rigid
        cloth[movable] = cloth[movable] + stiff * (avg[movable] - cloth[movable])
        below = cloth < surf
        cloth[below] = surf[below]
        rigid[below] = True
        if rigid.all() or float(np.max(np.abs(cloth - prev))) < 1e-4:
            break

    # Pass 3: classify ground returns in chunks against the simulated cloth surface.
    mask = np.zeros(n, dtype=bool)
    thr = float(threshold)
    for start in range(0, n, _CHUNK):
        check()
        p = xyz[start:start + _CHUNK]
        h_cloth = _bilinear_height(p[:, 0], p[:, 1], x0, y0, res, cloth)
        mask[start:start + len(p)] = np.abs(p[:, 2] - h_cloth) <= thr

    return mask, {
        "resolution": round(res, 4),
        "threshold": thr,
        "terrain": str(terrain).upper(),
        "rigidness": rigidness,
        "grid_shape": [int(ny), int(nx)],
        "ground_points": int(np.count_nonzero(mask)),
    }
