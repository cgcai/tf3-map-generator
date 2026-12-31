"""Shared 2-D grid and geometry helpers (CPU NumPy/SciPy)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def largest_component(mask: np.ndarray, conn8: bool = True) -> np.ndarray:
    """Return a boolean mask of only the largest connected component of *mask*."""
    struct = np.ones((3, 3), bool) if conn8 else None
    lab, n = ndimage.label(mask, structure=struct)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    return lab == (int(np.argmax(sizes)) + 1)


def trace_geodesic_path(
    dist: np.ndarray,
    start_y: int,
    start_x: int,
    max_steps: int | None = None,
) -> list[tuple[int, int]]:
    """Trace a steepest-descent 8-neighbour path from ``(start_y, start_x)`` down *dist*."""
    ny, nx = dist.shape
    limit = 4 * max(ny, nx) if max_steps is None else max_steps
    py, px = int(start_y), int(start_x)
    path: list[tuple[int, int]] = [(py, px)]
    for _ in range(limit):
        best_val = dist[py, px]
        by, bx = py, px
        for ddy in (-1, 0, 1):
            for ddx in (-1, 0, 1):
                qy, qx = py + ddy, px + ddx
                if 0 <= qy < ny and 0 <= qx < nx and dist[qy, qx] < best_val:
                    best_val = dist[qy, qx]
                    by, bx = qy, qx
        if by == py and bx == px:
            break
        py, px = by, bx
        path.append((py, px))
    return path


def smooth_min(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum of *a* and *b* with blend width *k*."""
    w = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - w) + a * w - k * w * (1.0 - w)


def smooth_max(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth maximum of *a* and *b* with blend width *k*."""
    w = np.clip(0.5 + 0.5 * (a - b) / k, 0.0, 1.0)
    return b * (1.0 - w) + a * w + k * w * (1.0 - w)
