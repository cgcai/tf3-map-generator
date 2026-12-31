"""Landscape evolution on the coarse or fine grid."""
from __future__ import annotations

import math
import zlib

import numpy as np

from .common import log
from .kernels import (
    diffuse,
    erode_deposit,
    flow_routing,
    flow_routing_random,
    priority_flood,
    slope_limit,
)


def evolve(
    h: np.ndarray,
    ocean: np.ndarray,
    U: np.ndarray,
    K: np.ndarray,
    kd: float | np.ndarray,
    G: float | np.ndarray,
    s_c: float | np.ndarray,
    dxc: float,
    steps: int,
    dt: float,
    a_c: float,
    pinned: np.ndarray | None = None,
    floor: np.ndarray | None = None,
    label: str = "evolution",
    flow_random: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run landscape evolution for *steps* iterations.

    Per step: priority-flood + D8 (or stochastic ``slope^flow_random``) routing,
    implicit stream power with deposition, hillslope diffusion, and threshold-
    slope limiting. *pinned* cells hold their height like the sea; *floor*
    bounds maximum incision depth. Returns ``(h, A_2d, rcv, order)``.
    """
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    nc = ocean.shape[0]
    fixed = ocean.copy() if pinned is None else (ocean | pinned)
    fxf = fixed.ravel().copy()
    ocf = ocean.ravel().copy()
    Uf = U.ravel().copy()
    Kf = K.ravel().copy()
    Gf = np.broadcast_to(G, ocean.shape).ravel().astype(np.float64).copy()
    sc2 = np.broadcast_to(s_c, ocean.shape).astype(np.float64).copy()
    coef = np.broadcast_to(kd, ocean.shape) * dt / dxc ** 2
    nsub = max(1, int(math.ceil(coef.max() / 0.2)))
    coef = (coef / nsub).astype(np.float64)
    h = h.astype(np.float64).copy()
    if steps == 0:
        hf, order, no = priority_flood(h.ravel(), ocf, nc, nc, 1e-4)
        if no != nc * nc:
            raise RuntimeError("unreachable cells in priority_flood")
        rcv, _, A = flow_routing(hf, ocf, order, nc, nc, dxc)
        return h, A.reshape(nc, nc), rcv, order
    # Without deposition the implicit solve is exact in one pass; the
    # sediment-flux iterations only matter when G > 0.
    n_iter = 3 if Gf.any() else 1
    salt = zlib.crc32(label.encode()) if flow_random > 0 else 0
    out: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for s in range(steps):
        hf, order, no = priority_flood(h.ravel(), ocf, nc, nc, 1e-4)
        if no != nc * nc:
            raise RuntimeError("unreachable cells in priority_flood")
        if flow_random > 0:
            if s == steps - 1:
                out = flow_routing(hf, ocf, order, nc, nc, dxc)
            step_seed = (int(seed) * 1000003 + s * 7919 + salt) & 0x7FFFFFFF
            rcv, dr, A = flow_routing_random(hf, ocf, order, nc, nc, dxc, float(flow_random), step_seed)
        else:
            rcv, dr, A = flow_routing(hf, ocf, order, nc, nc, dxc)
        erode_deposit(hf, fxf, order, rcv, dr, A, Kf, Uf, Gf, dt, 0.5, a_c, dxc * dxc, n_iter)
        hn = hf.reshape(nc, nc)
        diffuse(hn, fixed, coef, nsub)
        slope_limit(hn, fixed, sc2, dxc)
        if floor is not None:
            np.maximum(hn, floor, out=hn)
        h = hn
        if s % 20 == 0 or s == steps - 1:
            log(f"  {label} step {s + 1}/{steps}: max {h.max():.0f}, mean land {h[~ocean].mean():.1f}")
    if flow_random > 0 and out is not None:
        rcv, _, A = out
    return h, A.reshape(nc, nc), rcv, order
