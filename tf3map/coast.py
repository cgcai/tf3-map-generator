"""Coast-forming stages: post-glacial sea-level rise, delta building,
water connectivity, directional shelter, and seabed bathymetry.

South China analogue: the Pearl and Han River deltas filled drowned bays in
the last ~7000 years. Hills that were islands in those bays now stand out of
a flat deltaic plain, and the unfilled valleys along the coast stay as rias
with steep island-studded shores (Hong Kong, Xiamen).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import ndimage

from . import xp
from .common import UPSAMPLE
from .grid_utils import largest_component, trace_geodesic_path
from .kernels import priority_flood, sea_geodesic
from .noise import smoothstep, spectral_noise


def open_diagonals(ocean: np.ndarray) -> np.ndarray:
    """Flood one land cell wherever two sea cells touch only at a corner,
    so every arm of the sea is 4-connected. Interpolation closes corner-only
    links, which would cut narrow rias off at game resolution."""
    ocean = ocean.copy()
    for _ in range(50):
        a = ocean[:-1, :-1]
        b = ocean[:-1, 1:]
        c = ocean[1:, :-1]
        d = ocean[1:, 1:]
        d1 = a & d & ~b & ~c          # sea on the main diagonal only
        d2 = b & c & ~a & ~d          # sea on the anti-diagonal only
        if not (d1.any() or d2.any()):
            break
        ocean[:-1, 1:] |= d1          # flood the upper-right cell of the block
        ocean[:-1, :-1] |= d2         # flood the upper-left cell of the block
    return ocean


@xp.stage
def sea_from_contour(h: np.ndarray, min_island: float = 0.01e6, px: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """The sea at game resolution: everything below 0 m connected to the
    largest water body. Land specks smaller than *min_island* (m^2) are sunk."""
    X = xp.np
    hd = xp.dev(h)
    water = hd < 0
    lab, n = xp.label(water)
    if n == 0:
        return h, xp.host(water)
    ocean = lab == (int(X.argmax(xp.label_sizes(lab, n))) + 1)
    lab, n = xp.label(~ocean)
    small = X.concatenate([X.zeros(1, bool), xp.label_sizes(lab, n) < min_island / px ** 2])
    specks = small[lab]
    if specks.any():
        hd = X.where(specks, X.minimum(hd, -0.5), hd)
        ocean |= specks
    return xp.host(hd), xp.host(ocean)


def fill_isolated_water(h: Any, ocean: Any) -> Any:
    """Fill water (``h < 0``) not 8-way connected to *ocean* to ``0.3 m``.

    Runs on the active backend and returns a backend array. Use
    ``fill_isolated_water_host`` when calling from CPU code outside an
    ``@xp.stage`` function.
    """
    X = xp.np
    h = xp.dev(h)
    ocean = xp.dev(ocean)
    water = h < 0
    lab, n = xp.label(water)
    if n == 0:
        return h
    touches = X.zeros(n + 1, bool)
    touches[X.unique(lab[ocean & water])] = True
    touches[0] = False
    iso = water & ~touches[lab]
    h = h.copy()
    h[iso] = 0.3
    return h


@xp.stage
def fill_isolated_water_host(h: np.ndarray, ocean: np.ndarray) -> np.ndarray:
    """Stage-wrapped ``fill_isolated_water`` (host arrays in/out, GPU free & OOM fallback)."""
    return xp.host(fill_isolated_water(h, ocean))


def transgress(
    h: np.ndarray,
    ocean_p: np.ndarray,
    sea_frac: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Raise sea level until *sea_frac* of the map is under water.

    Uses the depression-filled surface so every flooded cell is connected to the
    open sea. Returns ``(new_heights, new_ocean, rise_m)``.
    """
    nc = h.shape[0]
    hf, _, _ = priority_flood(h.ravel(), ocean_p.ravel(), nc, nc, 1e-4)
    hf = hf.reshape(h.shape)
    rise = float(np.clip(np.quantile(hf, sea_frac), P["slr_min"], P["slr_max"]))
    ocean = hf < rise
    out = np.where(ocean, h, hf) - rise
    return out, ocean, rise


def build_delta(
    h: np.ndarray,
    ocean: np.ndarray,
    river: Mapping[str, Any],
    rng: np.random.Generator,
    dxc: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill the drowned valley and bay in front of a river mouth with a flat
    deltaic plain and carve a direct falling course across it to the delta front."""
    nc = h.shape[0]
    head = int(river["ys"][0]) * nc + int(river["xs"][0])
    depth = np.where(ocean, -h, 0.0)
    hy, hx = divmod(head, nc)
    seeds = [
        (hy + dy) * nc + (hx + dx)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if 0 <= hy + dy < nc and 0 <= hx + dx < nc and ocean[hy + dy, hx + dx]
    ]
    if not seeds:
        return h, ocean, np.zeros_like(ocean)
    g = sea_geodesic(ocean, depth, np.array(seeds, np.int64), dxc, 10.0)
    L = P["delta_len"] * (1.0 + 0.3 * spectral_noise(nc, rng, beta=2.5, lmax=3000 / dxc, lmin=300 / dxc))
    delta = ocean & (g < L) & (depth < P["delta_depth"])
    # Keep the part connected to the mouth; close small gaps without opening narrow inlets.
    delta = ndimage.binary_closing(delta, iterations=2) & ocean
    lab, _ = ndimage.label(delta, structure=np.ones((3, 3)))
    near = [lab[s // nc, s % nc] for s in seeds if lab[s // nc, s % nc] > 0]
    if not near:
        return h, ocean, np.zeros_like(ocean)
    delta = np.isin(lab, near)
    t = np.clip(g / np.maximum(L, 1.0), 0.0, 1.0)
    z = P["fp_mouth"] + (P["delta_z_front"] - P["fp_mouth"]) * t
    h = np.where(delta, z, h)
    ocean = ocean & ~delta
    # Bays closed off from the open sea silt up too (water stays one connected body).
    main_sea = largest_component(ocean, conn8=True)
    cut = ocean & ~main_sea
    if cut.any():
        h = np.where(cut, P["delta_z_front"], h)
        ocean = main_sea
        delta |= cut

    # Shortest course from the old mouth to the delta front, cut slightly below the plain.
    dseeds = [
        (hy + dy) * nc + (hx + dx)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if 0 <= hy + dy < nc and 0 <= hx + dx < nc and delta[hy + dy, hx + dx]
    ]
    front = delta & ndimage.binary_dilation(ocean, structure=np.ones((3, 3)))
    if dseeds and front.any():
        g2 = sea_geodesic(delta, np.zeros(delta.shape), np.array(dseeds, np.int64), dxc, 1.0)
        gf = np.where(front, g2, np.inf)
        k = int(np.argmin(gf))
        if np.isfinite(gf.flat[k]):
            py, px = divmod(k, nc)
            path = trace_geodesic_path(g2, py, px, max_steps=4 * nc)[::-1]
            K = max(len(path) - 1, 1)
            for i, (py, px) in enumerate(path):
                z_p = P["fp_mouth"] - 0.2 - (P["fp_mouth"] - P["delta_z_front"] + 0.1) * i / K
                h[py, px] = min(h[py, px], z_p)
    return h, ocean, delta


def shelter(land: np.ndarray, r_cells: int, n_dir: int = 16) -> Any:
    """Share of directions in which *land* lies within *r_cells* (map edges
    count as open sea). Runs on the active backend."""
    X = xp.np
    ny, nx = land.shape
    pad = r_cells + 1
    L = X.pad(xp.dev(land), pad, constant_values=False)
    hits = X.zeros((ny, nx), np.int32)
    for k in range(n_dir):
        a = 2 * np.pi * k / n_dir
        hit = X.zeros((ny, nx), bool)
        for t in range(2, r_cells + 1, 2):
            dy = int(round(t * np.sin(a)))
            dx = int(round(t * np.cos(a)))
            hit |= L[pad + dy:pad + dy + ny, pad + dx:pad + dx + nx]
        hits += hit
    return hits / n_dir


@xp.stage
def seabed(
    h: np.ndarray,
    ocean: np.ndarray,
    rivers: Sequence[Mapping[str, Any]],
    px: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Natural sea floor of a silty South China coast with rare deep-water
    harbours in sheltered rocky bays and widening troughs out to open water."""
    X = xp.np
    n = h.shape[0]
    ocean_d = xp.dev(ocean)
    hd = xp.dev(h)
    d, (iy, ix) = xp.edt(ocean_d, return_indices=True)
    d *= px
    land = ~ocean_d
    gy, gx = X.gradient(xp.gaussian_filter(X.where(land, hd, 0.0), 40.0 / px), px)
    rock = smoothstep(0.08, 0.35, X.hypot(gx, gy)[iy, ix])
    del iy, ix, gy, gx
    depth = (
        P["shelf_z0"]
        + P["shelf_near"] * (1.0 - X.exp(-d / P["shelf_near_len"]))
        + P["shelf_far"] * (1.0 - X.exp(-d / P["shelf_far_len"]))
        + P["shelf_rock"] * rock * (1.0 - X.exp(-d / 60.0))
    )
    out = X.where(ocean_d, -depth, hd)

    # Pick deep-water harbours on the 16 m coarse grid.
    s = UPSAMPLE
    oc = ocean[::s, ::s]
    dc = xp.host(d[::s, ::s])
    rk = xp.host(rock[::s, ::s])
    shel = xp.host(shelter(~oc, int(2500.0 / (px * s))))
    score = np.where(oc & (dc > 30.0) & (dc < 500.0), shel * (0.4 + 0.6 * rk), 0.0)
    yy, xx = np.mgrid[0:oc.shape[0], 0:oc.shape[1]]
    for r in rivers:                                   # not in front of river mouths
        my, mx = r["ys"][0] * UPSAMPLE, r["xs"][0] * UPSAMPLE
        score[np.hypot(yy * s - my, xx * s - mx) * px < 2500.0] = 0.0
    sites: list[tuple[int, int]] = []
    for i in range(P["n_harbours"]):
        j = int(np.argmax(score))
        if score.flat[j] < (0.1 if i == 0 else P["harbour_min_shelter"]):
            break
        cy, cx = divmod(j, oc.shape[1])
        sites.append((cx * s, cy * s))
        score[np.hypot(yy - cy, xx - cx) * px * s < 4000.0] = 0.0
    if not sites:
        return xp.host(out), sites

    H = P["harbour_depth"]
    R = P["harbour_radius"]
    base_c = xp.host(depth[::s, ::s])
    nyc, nxc = oc.shape
    mid = 3.0 * np.exp(-dc / 150.0)                    # keep trough down mid-water
    wgt = np.zeros(oc.shape)
    for cx, cy in sites:
        src = np.array([(cy // s) * nxc + cx // s], np.int64)
        g = sea_geodesic(oc, np.zeros(oc.shape), src, px * s, 1.0)
        wgt = np.maximum(wgt, np.where(np.isfinite(g), np.exp(-(g / R) ** 2), 0.0))
        gf = sea_geodesic(oc, mid, src, px * s, 1.0)
        deep = np.isfinite(gf) & (base_c > 0.9 * H)
        if not deep.any():
            continue
        k = int(np.argmin(np.where(deep, gf, np.inf)))
        py, pxx = divmod(k, nxc)
        path = np.array(trace_geodesic_path(gf, py, pxx, max_steps=4 * nyc)[::-1])
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))]) * px * s
        sig = P["harbour_trough_w"] + P["harbour_trough_widen"] * arc
        on = np.ones(oc.shape, bool)
        on[path[:, 0], path[:, 1]] = False
        dp, (jy, jx) = ndimage.distance_transform_edt(on, return_indices=True)
        amap = np.zeros(oc.shape)
        amap[path[:, 0], path[:, 1]] = sig
        wgt = np.maximum(wgt, np.where(oc, np.exp(-(dp * px * s / amap[jy, jx]) ** 2), 0.0))
    w = ndimage.zoom(wgt, s, order=1, grid_mode=True, mode="nearest")[:n, :n]
    w = np.pad(w, ((0, n - w.shape[0]), (0, n - w.shape[1])), mode="edge")
    w = xp.dev(np.where(ocean, w, 0.0))
    deep_h = -H * (1.0 - X.exp(-d / P["harbour_shore_len"]))
    out = X.where(ocean_d, X.minimum(out, out + w * (deep_h - out)), out)
    return xp.host(out), sites
