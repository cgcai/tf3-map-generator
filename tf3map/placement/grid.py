"""Grid, convolution, distance, geometry, selection, and logging helpers."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

from .config import DX

Cell = tuple[int, int]

_FFT_CACHE: dict[tuple[tuple[int, ...], str, bytes, tuple[int, ...]], np.ndarray] = {}
_FFT_CACHE_MAX = 64


def log(msg: str) -> None:
    """Print an untimestamped line to stdout (parsed by ``tools/package_map.py``)."""
    print(msg, flush=True)


def disk_kernel(r_m: float) -> np.ndarray:
    """Return a binary float64 disk kernel of radius *r_m* metres on the DX grid."""
    r = max(1, int(round(r_m / DX)))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.float64)


def conv_same(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Linear 'same' convolution via real FFT (kernel spectra cached)."""
    s = [sfft.next_fast_len(a.shape[d] + k.shape[d] - 1, real=True) for d in (0, 1)]
    key = (k.shape, k.dtype.str, k.tobytes(), tuple(s))
    if key not in _FFT_CACHE:
        if len(_FFT_CACHE) >= _FFT_CACHE_MAX:
            _FFT_CACHE.pop(next(iter(_FFT_CACHE)))
        _FFT_CACHE[key] = sfft.rfft2(k, s)
    out = sfft.irfft2(sfft.rfft2(a, s) * _FFT_CACHE[key], s)
    o0, o1 = (k.shape[0] - 1) // 2, (k.shape[1] - 1) // 2
    return out[o0:o0 + a.shape[0], o1:o1 + a.shape[1]]


def blur(a: np.ndarray, sigma_m: float) -> np.ndarray:
    """Gaussian blur with sigma in metres; decimated for large sigmas."""
    f = max(1, int(sigma_m / DX / 6))
    if f == 1:
        return ndimage.gaussian_filter(a.astype(np.float64), sigma_m / DX)
    n0, n1 = a.shape
    m0, m1 = -(-n0 // f), -(-n1 // f)
    p = np.pad(a.astype(np.float64), ((0, m0 * f - n0), (0, m1 * f - n1)), mode="edge")
    c = ndimage.gaussian_filter(p.reshape(m0, f, m1, f).mean((1, 3)), sigma_m / DX / f)
    return ndimage.zoom(c, f, order=1, grid_mode=True, mode="nearest")[:n0, :n1]


def smooth_noise(shape: tuple[int, int], rng: np.random.Generator, sigma_m: float) -> np.ndarray:
    """Unit-variance Gaussian-smoothed random noise field."""
    z = blur(rng.standard_normal(shape), sigma_m)
    return z / (z.std() + 1e-9)


def edt(m: np.ndarray) -> np.ndarray:
    """Distance (m) from every cell to the nearest True cell of *m*."""
    return ndimage.distance_transform_edt(~m) * DX if m.any() else np.full(m.shape, 1e9)


def dist_to(points: Sequence[Cell], shape: tuple[int, int]) -> np.ndarray:
    """Distance (m) from every cell to the nearest of *points* ``[(i, j), ...]``."""
    if not len(points):
        return np.full(shape, 1e9)
    m = np.zeros(shape, bool)
    for i, j in points:
        m[i, j] = True
    return edt(m)


def window(shape: tuple[int, int], i: int, j: int, r: int) -> tuple[tuple[slice, slice], np.ndarray]:
    """Return clipped slice and squared distance (m^2) array for a square window of radius *r* cells."""
    i0, i1 = max(0, i - r), min(shape[0], i + r + 1)
    j0, j1 = max(0, j - r), min(shape[1], j + r + 1)
    yy, xx = np.ogrid[i0 - i:i1 - i, j0 - j:j1 - j]
    return np.s_[i0:i1, j0:j1], (yy * yy + xx * xx) * DX * DX


def block(score: np.ndarray, i: int, j: int, r_m: float) -> None:
    """Mask out cells within *r_m* metres of ``(i, j)`` in *score* in-place."""
    sl, d2 = window(score.shape, i, j, int(math.ceil(r_m / DX)))
    score[sl][d2 <= r_m * r_m] = -np.inf


def nms(
    cells: Sequence[Any] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    r_m: float,
    limit: int = 99,
) -> list[tuple[Cell, float]]:
    """Cells sorted by value (desc), dropping any within *r_m* of a kept one."""
    out: list[tuple[Cell, float]] = []
    for k in np.argsort(-np.asarray(values), kind="stable"):
        c = cells[k]
        if all(math.hypot(c[0] - o[0], c[1] - o[1]) * DX >= r_m for o, _ in out):
            out.append(((int(c[0]), int(c[1])), float(values[k])))
            if len(out) >= limit:
                break
    return out


def gauss(x: np.ndarray | float, mu: float, sd: float) -> np.ndarray | float:
    """Unnormalized Gaussian bell curve ``exp(-((x - mu) / sd) ** 2)``."""
    return np.exp(-((x - mu) / sd) ** 2)


def cdist(a: Cell, b: Cell) -> float:
    """Euclidean distance (m) between two analysis grid cells."""
    return math.hypot(a[0] - b[0], a[1] - b[1]) * DX


def seg_dist(p: Cell, a: Cell, b: Cell) -> float:
    """Distance (cells) from point *p* to line segment *a*-*b*."""
    ax, ay, bx, by, px, py = a[0], a[1], b[0], b[1], p[0], p[1]
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / max(1e-9, dx * dx + dy * dy)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def pick(
    score: np.ndarray,
    n: int,
    spacing: float,
    accept: Callable[[int, int], bool],
    repel: float = 0.0,
    tries: int = 400,
) -> tuple[list[Cell], int]:
    """Greedy picker: best cell passing *accept(i, j)*, blocking *spacing* around it.

    Returns ``(picks, fails)`` where *fails* counts cells rejected by *accept*.
    """
    s, pts, fails = score.copy(), [], 0
    while len(pts) < n:
        k = int(np.argmax(s))
        if not s.flat[k] > 0:
            break
        i, j = divmod(k, s.shape[1])
        if not accept(i, j):
            fails += 1
            block(s, i, j, 48.0 if fails < 100 else 120.0)
            if fails > tries:
                break
            continue
        pts.append((i, j))
        if repel:
            sl, d2 = window(s.shape, i, j, int(math.ceil(2 * repel / DX)))
            s[sl] *= 1.0 - 0.6 * np.exp(-d2 / repel ** 2)
        block(s, i, j, spacing)
    return pts, fails


def compass(di: float, dj: float) -> str:
    """8-point compass name of a grid offset (rows grow southwards)."""
    a = math.degrees(math.atan2(-di, dj)) % 360
    return ("E", "NE", "N", "NW", "W", "SW", "S", "SE")[int((a + 22.5) // 45) % 8]
