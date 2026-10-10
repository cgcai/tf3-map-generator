"""Landscape evolution on the coarse grid."""
import math
import zlib

import numpy as np

from .common import log
from .kernels import priority_flood, flow_routing, flow_routing_random, erode_deposit, diffuse, slope_limit


def evolve(h, ocean, U, K, kd, G, s_c, dxc, steps, dt, a_c, pinned=None, floor=None, label="evolution",
           flow_random=0.0, seed=0):
    """Landscape evolution on the coarse grid. Per step: priority-flood +
    D8 routing, implicit stream power with deposition, hillslope diffusion,
    then the threshold-slope limit. `pinned` cells (graded river corridors)
    keep their height like the sea does. With `floor`, no cell is cut below
    it (bounds how deep the 4 m gullies may get).

    flow_random (param "flow_random") > 0: instead of D8, every step draws
    each cell's receiver among its downslope neighbours with probability
    ~ slope^flow_random (seeded by `seed`, the step and `label`), so trunk
    valleys stop locking onto grid rows and diagonals. The routing returned
    for the callers (raise_relief, ...) is still D8 of the last step."""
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
    salt = zlib.crc32(label.encode()) if flow_random > 0 else 0
    for s in range(steps):
        hf, order, no = priority_flood(h.ravel(), ocf, nc, nc, 1e-4)
        assert no == nc * nc, "unreachable cells"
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
    if flow_random > 0:
        rcv, _, A = out
    return h, A.reshape(nc, nc), rcv, order
