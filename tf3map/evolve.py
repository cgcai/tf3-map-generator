"""Landscape evolution on the coarse grid."""
import math

import numpy as np

from .common import log
from .kernels import priority_flood, flow_routing, erode_deposit, diffuse, slope_limit


def evolve(h, ocean, U, K, kd, G, s_c, dxc, steps, dt, a_c, pinned=None, floor=None, label="evolution"):
    """Landscape evolution on the coarse grid. Per step: priority-flood +
    D8 routing, implicit stream power with deposition, hillslope diffusion,
    then the threshold-slope limit. `pinned` cells (graded river corridors)
    keep their height like the sea does. With `floor`, no cell is cut below
    it (bounds how deep the 4 m gullies may get)."""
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
    # without deposition the implicit solve is exact in one pass; the
    # sediment-flux iterations only matter when G > 0
    n_iter = 3 if Gf.any() else 1
    for s in range(steps):
        hf, order, no = priority_flood(h.ravel(), ocf, nc, nc, 1e-4)
        assert no == nc * nc, "unreachable cells"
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
    return h, A.reshape(nc, nc), rcv, order
