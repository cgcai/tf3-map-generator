"""Shared helpers and Numba kernels for the ``islands`` theme subpackage."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numba import njit
from scipy import ndimage

from ..common import PX_FINE, UPSAMPLE
from ..grid_utils import largest_component
from ..noise import spectral_noise
from . import RIDGE_LEVELS

__all__ = [
    "RIDGE_LEVELS",
    "_axial",
    "_bed_fall",
    "_coarse_noise",
    "_crest",
    "_edge_dist",
    "_flow_length",
    "_grade_label",
    "_main_water",
    "_open_noisy",
    "_reach",
    "_rng",
]


def _rng(seed: int, tag: int) -> np.random.Generator:
    """Deterministic sub-stream keyed by *(seed, tag)*."""
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, tag])


def _open_noisy(mask: np.ndarray, r: float, nz: np.ndarray, amp: float = 0.35) -> np.ndarray:
    """Morphological opening by a disk whose radius (*r* cells) wanders with
    *nz* (std ~1) by +/- *amp*, so kept water ends in irregular coves."""
    rr = r * np.clip(1.0 + amp * nz, 0.4, 1.8)
    core = ndimage.distance_transform_edt(mask) > rr
    return (ndimage.distance_transform_edt(~core) <= rr) & mask


def _main_water(ocean: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected sea body."""
    return largest_component(ocean, conn8=True)


def _coarse_noise(nc: int, rng: np.random.Generator, lmax: float, lmin: float) -> np.ndarray:
    """Band-limited 1/f spectral noise on the coarse grid (wavelengths in m)."""
    dxc = PX_FINE * UPSAMPLE
    return spectral_noise(nc, rng, beta=2.5, lmax=lmax / dxc, lmin=lmin / dxc, pad=1.3)


def _axial(shape: tuple[int, int], main: Mapping[str, Any], dx: float) -> np.ndarray:
    """Coordinate along the main island's long axis (m from its centre)."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    return (xx * dx - main["cx"]) * math.cos(main["phi"]) + (yy * dx - main["cy"]) * math.sin(main["phi"])


def _crest(
    h: np.ndarray,
    a: np.ndarray,
    band: np.ndarray,
    binw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Highest height per bin of width *binw* (m) along *a* within *band*.

    Returns ``(bin_starts, crest_heights, bin_indices)`` with ``-inf`` where
    a bin has no cells in *band*.
    """
    a0 = float(a[band].min())
    idx = ((a - a0) / binw).astype(np.int64)
    nb = int(idx[band].max()) + 1
    c = np.full(nb, -np.inf)
    np.maximum.at(c, idx[band], h[band])
    return a0 + binw * np.arange(nb), c, idx


def _edge_dist(x: np.ndarray, y: np.ndarray, side: float) -> np.ndarray:
    """Distance from each ``(x, y)`` coordinate to the nearest edge of ``[0, side]^2``."""
    return np.minimum(np.minimum(x, side - x), np.minimum(y, side - y))


@njit(cache=True)
def _bed_fall(o, rcv, order, mask):
    """From the sea up (flood order): each masked cell stands at least 1 mm
    above its receiver so no closed hollow remains."""
    for j in range(order.size):
        c = order[j]
        rc = rcv[c]
        if mask[c] and rc != c and o[c] < o[rc] + 1e-3:
            o[c] = o[rc] + 1e-3


@njit(cache=True)
def _flow_length(order, rcv, dr, ocean):
    """Distance (m) from each cell to the sea along its drainage path."""
    n = order.size
    L = np.zeros(n)
    for j in range(n):
        c = order[j]
        r = rcv[c]
        if ocean[c] or r == c:
            L[c] = 0.0
        else:
            L[c] = L[r] + dr[c]
    return L


@njit(cache=True)
def _grade_label(H, g, dx):
    """Components of cells ``H >= 0`` joined by 8-neighbour steps that climb
    or fall at most *g* (m/m): where a road may wind without a steeper step."""
    ny, nx = H.shape
    lab = np.zeros((ny, nx), np.int32)
    q = np.empty(ny * nx, np.int64)
    k = 0
    for i0 in range(ny):
        for j0 in range(nx):
            if lab[i0, j0] != 0 or H[i0, j0] < 0:
                continue
            k += 1
            lab[i0, j0] = k
            n = 0
            q[n] = i0 * nx + j0
            n += 1
            hd = 0
            while hd < n:
                c = q[hd]
                hd += 1
                y = c // nx
                x = c - y * nx
                for dy in (-1, 0, 1):
                    for dxx in (-1, 0, 1):
                        if dy == 0 and dxx == 0:
                            continue
                        yy = y + dy
                        xx = x + dxx
                        if yy < 0 or yy >= ny or xx < 0 or xx >= nx or lab[yy, xx] != 0 or H[yy, xx] < 0:
                            continue
                        L = dx * (1.4142 if dy != 0 and dxx != 0 else 1.0)
                        if abs(H[yy, xx] - H[y, x]) <= g * L:
                            lab[yy, xx] = k
                            q[n] = yy * nx + xx
                            n += 1
    return lab


@njit(cache=True)
def _reach(H, src, g, dx):
    """Cells reachable from *src* by 8-neighbour steps climbing or falling at
    most *g* (m/m) on dry land (``H >= 0``)."""
    ny, nx = H.shape
    seen = src.copy()
    q = np.empty(ny * nx, np.int64)
    n = 0
    for i in range(ny):
        for j in range(nx):
            if src[i, j]:
                q[n] = i * nx + j
                n += 1
    k = 0
    while k < n:
        c = q[k]
        k += 1
        y = c // nx
        x = c - y * nx
        for dy in (-1, 0, 1):
            for dxx in (-1, 0, 1):
                if dy == 0 and dxx == 0:
                    continue
                yy = y + dy
                xx = x + dxx
                if yy < 0 or yy >= ny or xx < 0 or xx >= nx or seen[yy, xx]:
                    continue
                L = dx * (1.4142 if dy != 0 and dxx != 0 else 1.0)
                if abs(H[yy, xx] - H[y, x]) <= g * L and H[yy, xx] >= 0.0:
                    seen[yy, xx] = True
                    q[n] = yy * nx + xx
                    n += 1
    return seen
