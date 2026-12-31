"""Dividing ridge height enforcement and coastal strand-plain route round an open end."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import ndimage

from ..grid_utils import largest_component, trace_geodesic_path
from ..kernels import sea_geodesic
from ..noise import smoothstep, spectral_noise
from ._common import _axial, _crest, _edge_dist, _grade_label, _rng


def ensure_ridge(
    hc: np.ndarray,
    ocean_c: np.ndarray,
    zones: Mapping[str, Any],
    P: Mapping[str, Any],
    dxc: float,
) -> tuple[np.ndarray, float, float]:
    """Keep the dividing ridge a barrier of moderate height by smoothly scaling
    crest-zone relief between ``ridge_crest_min`` and the seed's ``crest_max``."""
    main = zones["main"]
    rd = zones["ridge"]
    a = _axial(hc.shape, main, dxc)
    d_sp = zones["d_sp"]
    land = ~ocean_c & zones["main_land"]
    band = land & (np.abs(d_sp) < 1200.0)
    if not band.any():
        return hc, 1.0, 1.0
    lo, hi = -(rd["lo_m"] + 0.03 * rd["L_lo"]), rd["hi_m"] + 0.03 * rd["L_hi"]
    taper = smoothstep(40.0, 350.0, ndimage.distance_transform_edt(~ocean_c) * dxc)
    w = np.exp(-(d_sp / P["ridge_bump_w"]) ** 2) * taper
    w_dn = np.exp(-(d_sp / (1.6 * P["ridge_bump_w"])) ** 2)
    k_hi, k_lo = 1.0, 1.0
    for it in range(3):
        a_bins, c, _ = _crest(hc, a, band, 100.0)
        fin = np.isfinite(c)
        tgt = np.full(c.shape, P["ridge_crest_min"])
        inside = (a_bins + 50.0 > lo) & (a_bins + 50.0 < hi) & fin
        if it == 0:
            k_up = np.where(inside, np.clip(1.08 * tgt / np.maximum(c, 50.0), 1.0, 2.2), 1.0)
        else:
            k_up = np.ones(c.shape)
        k_dn = np.where(fin, np.clip(rd["crest_max"] / np.maximum(c, 1.0), 0.55, 1.0), 1.0)
        if k_up.max() <= 1.0 and k_dn.min() >= 0.995:
            break
        k_up = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(k_up, 5), 3.0)
        k_dn = ndimage.gaussian_filter1d(ndimage.minimum_filter1d(k_dn, 5), 3.0)
        k_hi, k_lo = max(k_hi, float(k_up.max())), min(k_lo, float(k_dn.min()))
        f = (
            (1.0 + (np.interp(a, a_bins + 50.0, k_up) - 1.0) * w)
            * (1.0 + (np.interp(a, a_bins + 50.0, k_dn) - 1.0) * w_dn)
        )
        hc = np.where(land, hc * f, hc)
    return hc, k_hi, k_lo


def _crest_block(
    shape: tuple[int, int],
    zones: Mapping[str, Any],
    dx: float,
    H: np.ndarray,
    w: float = 1000.0,
    h_min: float = 100.0,
) -> np.ndarray:
    """Ridge crest zone mask on a grid of spacing *dx*: within *w* m of the
    ridge line, over its full span, where ground stands above *h_min*."""
    rd = zones["ridge"]
    nc = zones["d_sp"].shape[0]
    if shape[0] != nc:
        s = (nc - 1) / max(shape[0] - 1, 1)
        iy = np.clip(np.round(np.arange(shape[0]) * s).astype(int), 0, nc - 1)
        d_sp = zones["d_sp"][np.ix_(iy, iy)]
    else:
        d_sp = zones["d_sp"]
    a = _axial(shape, zones["main"], dx)
    span = (a > -rd["lo_m"] - 0.15 * rd["L_lo"]) & (a < rd["hi_m"] + 0.15 * rd["L_hi"])
    return (np.abs(d_sp) < w) & span & (H > h_min)


def _lowland_parts(
    H: np.ndarray,
    main: np.ndarray,
    block: np.ndarray,
    dx: float,
    g: float,
    low_h: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float]]]:
    """Lowland (< *low_h*) components on *main* joined by roads at grade <= *g*
    with *block* excluded. Returns ``(labels, low_mask, [(label, share), ...])``."""
    Hm = np.where(main & ~block, H, -1.0)
    lab = _grade_label(Hm, g, dx)
    low = main & (H < low_h) & ~block
    c = np.bincount(lab[low].ravel(), minlength=int(lab.max()) + 1).astype(np.float64)
    c[0] = 0.0
    tot = max(float(c.sum()), 1.0)
    order = np.argsort(c)[::-1]
    return lab, low, [(int(i), c[i] / tot) for i in order[:6] if c[i] > 0]


def _cut_off(parts: list[tuple[int, float]], minor: float) -> int | None:
    """First component after the largest holding at least *minor* of the lowland."""
    for lab_, q in parts[1:]:
        if q >= minor:
            return lab_
    return None


def _coastal_plain(
    hc: np.ndarray,
    ocean_c: np.ndarray,
    main: np.ndarray,
    block: np.ndarray,
    C1: np.ndarray,
    C2: np.ndarray,
    dxc: float,
    P: Mapping[str, Any],
    rng: np.random.Generator,
    avoid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Join two lowland parts (*C1*, *C2*) with a prograded strand plain built
    out into the shallow sea along the lowest-cost coastal stretch."""
    trav = main & ~block
    d_sea = ndimage.distance_transform_edt(~ocean_c) * dxc
    cost = np.maximum(hc - 4.0, 0.0) + 0.02 * np.maximum(d_sea - 150.0, 0.0)
    ok = False
    g = np.empty(0)
    k = 0
    for tr in ((trav & ~avoid, trav) if avoid is not None else (trav,)):
        src = np.flatnonzero((C1 & tr).ravel()).astype(np.int64)
        if src.size == 0:
            continue
        g = sea_geodesic(tr, cost, src, dxc, 6.0)
        gb = np.where(C2 & tr, g, np.inf)
        k = int(np.argmin(gb))
        if np.isfinite(gb.flat[k]):
            ok = True
            break
    if not ok:
        return hc, np.zeros(hc.shape), np.zeros(hc.shape, bool)
    ny, nx = hc.shape
    py, px_ = divmod(k, nx)
    path = np.array(trace_geodesic_path(g, py, px_, max_steps=4 * ny))
    on = np.ones(hc.shape, bool)
    on[path[:, 0], path[:, 1]] = False
    dist = ndimage.distance_transform_edt(on) * dxc
    nz = spectral_noise(ny, rng, beta=2.6, lmax=900 / dxc, lmin=150 / dxc, pad=1.3)
    nz2 = spectral_noise(ny, rng, beta=2.4, lmax=700 / dxc, lmin=120 / dxc, pad=1.3)
    D = P["terrace_w"] * np.clip(1.0 + 0.4 * nz, 0.75, 1.7)
    s = np.clip((P["terrace_w"] + 700.0 - dist) / 500.0, 0.0, 1.0)
    s = s * s * (3.0 - 2.0 * s)
    d_main = ndimage.distance_transform_edt(~main) * dxc
    other = ~ocean_c & ~main
    d_other = ndimage.distance_transform_edt(~other) * dxc if other.any() else np.full(hc.shape, 1e9)
    side = (ny - 1) * dxc
    yy, xx = np.mgrid[0:ny, 0:nx] * dxc
    edge = _edge_dist(xx, yy, side)
    grow = ocean_c & (d_main < D * s) & (d_other > P["terrace_gap"]) & (edge > P["isl_edge_keep"] + 80.0)
    grow = (ndimage.gaussian_filter(grow.astype(np.float64), 1.5) > 0.5) & ocean_c & (d_other > P["terrace_gap"])
    lab_g, _ = ndimage.label(grow | main, structure=np.ones((3, 3)))
    keep = np.unique(lab_g[main])
    grow &= np.isin(lab_g, keep[keep > 0])
    if not grow.any():
        return hc, np.zeros(hc.shape), grow
    ocean_n = ocean_c & ~grow
    d_new = ndimage.distance_transform_edt(~ocean_n) * dxc
    zp = np.clip(P["terrace_z0"] + P["terrace_rise"] * d_new + 0.6 * nz2, 1.2, P["terrace_h"])
    lam = P["terrace_ridge_l"]
    zp = zp + (
        P["terrace_ridge_h"]
        * np.exp(-d_new / 350.0)
        * np.cos(2.0 * math.pi * d_new / lam + 1.5 * nz2)
        * smoothstep(20.0, 60.0, d_new)
    )
    new = np.where(grow, zp, hc)
    # Coves and low ground just behind the old shore raised to the plain.
    behind = main & (s > 0.3) & (d_new < D + 200.0)
    new = np.where(behind & (hc < zp), zp, new)
    # Concave colluvial apron at the old sea cliff's foot.
    dd, (iy_, ix_) = ndimage.distance_transform_edt(~grow, return_indices=True)
    dd = dd * dxc
    apron = new[iy_, ix_] + dd * dd / (2.0 * P["terrace_foot_r"])
    toe = main & ~grow & (hc > new[iy_, ix_] + 2.0) & (dd < P["terrace_foot_w"])
    new = np.where(toe & (new < apron), apron, new)
    del dd, iy_, ix_, apron
    wt = np.where(grow | (behind & (hc < zp + 1.0)), 1.0, 0.0) * smoothstep(0.2, 0.6, s)
    return new, wt, grow


def ensure_route_round(
    hc: np.ndarray,
    w: np.ndarray,
    ocean_c: np.ndarray,
    zones: dict[str, Any],
    dxc: float,
    P: Mapping[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Ensure a coastal road route at grade <= ``round_grade_c`` joins the main
    island's lowland into one part (with the crest zone blocked), building up
    to ``round_terraces`` prograded strand plains where spurs cut a plain off.

    Accepts the already-computed alluvial-filled ``(hc, w)`` from
    :func:`~tf3map.islands.plains.alluvial_fill`.
    """
    land = ~ocean_c
    if not land.any():
        return hc, w, 0, ocean_c
    main = largest_component(land, conn8=True)
    block = _crest_block(hc.shape, zones, dxc, hc)
    rng = _rng(seed, 0x7E2)
    # Round the open end of the ridge: stay off the closed half of the ridge line.
    rd = zones["ridge"]
    avoid = None
    if bool(rd["ends"][0]) != bool(rd["ends"][1]):
        a = _axial(hc.shape, zones["main"], dxc)
        sgn = 1.0 if rd["ends"][0] else -1.0
        avoid = (sgn * (a - 0.5 * (rd["lo_m"] + rd["hi_m"])) > 0) & (np.abs(zones["d_sp"]) < P["round_avoid_w"])
    for k in range(P["round_terraces"] + 1):
        H = np.where(land, ndimage.gaussian_filter(hc, 0.7), -1.0)
        labg, low, parts = _lowland_parts(H, main, block, dxc, P["round_grade_c"], 30.0)
        sb = _cut_off(parts, P["round_minor"])
        if sb is None or k == P["round_terraces"]:
            return hc, w, k, ocean_c
        C1 = (labg == parts[0][0]) & low
        C2 = (labg == sb) & low
        hc, wt, grow = _coastal_plain(hc, ocean_c, main, block, C1, C2, dxc, P, rng, avoid)
        w = np.maximum(w, wt)
        ocean_c = ocean_c & ~grow
        main = main | grow
        land = ~ocean_c
        ys, xs = np.nonzero(wt > 0.5)
        if ys.size:
            zones.setdefault("terraces", []).append((float(xs.mean()) * dxc, float(ys.mean()) * dxc))
    return hc, w, P["round_terraces"], ocean_c
