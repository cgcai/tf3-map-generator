"""Seabed bathymetry, natural deep-water harbours, beach grading, pit filling, steep softening, and islet masks."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import ndimage

from .. import xp
from ..coast import shelter
from ..common import PX_FINE
from ..grid_utils import trace_geodesic_path
from ..kernels import priority_flood, sea_geodesic
from ..noise import smoothstep


def _harbour_weight(
    ocean: np.ndarray,
    dmid: np.ndarray,
    site: tuple[int, int],
    R: float,
    px_c: float,
) -> np.ndarray:
    """Weight (0..1, coarse grid) of a natural deep harbour bowl plus mid-water
    trough reaching open water (> 900 m from land)."""
    nyc, nxc = ocean.shape
    src = np.array([site[0] * nxc + site[1]], np.int64)
    g = sea_geodesic(ocean, np.zeros(ocean.shape), src, px_c, 1.0)
    wgt = np.where(np.isfinite(g), np.exp(-(g / R) ** 2), 0.0)
    mid = 3.0 * np.exp(-dmid / 150.0)                 # near the shores is dear: keep to mid-water
    gf = sea_geodesic(ocean, mid, src, px_c, 1.0)
    deep = np.isfinite(gf) & (dmid > 900.0)
    if deep.any():
        k = int(np.argmin(np.where(deep, gf, np.inf)))
        py, pxx = divmod(k, nxc)
        path = np.array(trace_geodesic_path(gf, py, pxx, max_steps=4 * nyc)[::-1])
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))]) * px_c
        sig = 200.0 + 0.15 * arc
        on = np.ones(ocean.shape, bool)
        on[path[:, 0], path[:, 1]] = False
        dp, (jy, jx) = ndimage.distance_transform_edt(on, return_indices=True)
        amap = np.zeros(ocean.shape)
        amap[path[:, 0], path[:, 1]] = sig
        wgt = np.maximum(wgt, np.where(ocean, np.exp(-(dp * px_c / np.maximum(amap[jy, jx], 1.0)) ** 2), 0.0))
    return wgt


def harbours(
    h: np.ndarray,
    ocean: np.ndarray,
    v: Mapping[str, Any] | None,
    vfoot: np.ndarray,
    px: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray]:
    """Select natural deep-water harbours on a 16 m grid (volcano strait and
    most sheltered rocky bay(s)). Returns ``(weight_4m, sites_4m_xy, shelter_16m)``."""
    s = 4
    n = h.shape[0]
    oc = ocean[::s, ::s]
    pc = px * s
    land = ~oc
    with xp.cpu(not xp.big(oc)):
        shel = xp.host(shelter(land, int(2500.0 / pc)))
    dc = ndimage.distance_transform_edt(oc) * pc
    hl = h[::s, ::s]
    gy, gx = np.gradient(ndimage.gaussian_filter(np.where(land, hl, 0.0), 2.5), pc)
    _, (iy, ix) = ndimage.distance_transform_edt(oc, return_indices=True)
    rock = smoothstep(0.08, 0.35, np.hypot(gx, gy)[iy, ix])
    sites: list[tuple[int, int]] = []
    wgt = np.zeros(oc.shape)
    vf = vfoot[::s, ::s] & land
    if v is not None and not v["joined"] and vf.any():
        d_v = ndimage.distance_transform_edt(~vf) * pc
        other = land & ~ndimage.binary_dilation(vf, iterations=3)
        d_o = ndimage.distance_transform_edt(~other) * pc
        gapw = float((d_v + d_o)[oc].min())
        if gapw < 2500.0:
            st = oc & (d_v + d_o < gapw + 150.0)
            k = int(np.argmin(np.where(st, np.abs(d_v - d_o), np.inf)))
            cy, cx = divmod(k, oc.shape[1])
            R = max(P["isl_harbour_r"], 1.2 * gapw)
            wgt = np.maximum(wgt, _harbour_weight(oc, dc, (cy, cx), R, pc))
            sites.append((cx * s, cy * s))
    yy, xx = np.mgrid[0:oc.shape[0], 0:oc.shape[1]]
    score = np.where(oc & (dc > 40.0) & (dc < 500.0), shel * (0.4 + 0.6 * rock), 0.0)
    for x, y in sites:
        score[np.hypot(yy * s - y, xx * s - x) * px < 3500.0] = 0.0
    while len(sites) < P["n_harbours"]:
        j = int(np.argmax(score))
        if score.flat[j] < (0.1 if not sites else P["harbour_min_shelter"]):
            break
        cy, cx = divmod(j, oc.shape[1])
        wgt = np.maximum(wgt, _harbour_weight(oc, dc, (cy, cx), P["isl_harbour_r"], pc))
        sites.append((cx * s, cy * s))
        score[np.hypot(yy - cy, xx - cx) * pc < 3500.0] = 0.0
    w = ndimage.zoom(wgt, s, order=1, grid_mode=True, mode="nearest")[:n, :n]
    w = np.pad(w, ((0, n - w.shape[0]), (0, n - w.shape[1])), mode="edge")
    return np.where(ocean, w, 0.0), sites, shel


@xp.stage
def reef_seabed(
    h: np.ndarray,
    ocean: np.ndarray,
    gap: np.ndarray,
    harb: np.ndarray,
    shel: np.ndarray,
    nW: np.ndarray,
    nF: np.ndarray,
    nD: np.ndarray,
    nB: np.ndarray,
    nP: np.ndarray,
    px: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Tropical island bathymetry: fringing reef flats/drop-offs along gentle
    coasts, valley/harbour gaps, shelves, rocky inshore deeps, and deep-water
    harbours. Returns ``(heights, reef_weight)``."""
    X = xp.np
    oc = xp.dev(ocean)
    hd = xp.dev(h)
    d, (iy, ix) = xp.edt(oc, return_indices=True)
    d *= px
    land = ~oc
    gy, gx = X.gradient(xp.gaussian_filter(X.where(land, hd, 0.0), 40.0 / px), px)
    rock = smoothstep(0.1, 0.4, X.hypot(gx, gy)[iy, ix])
    del gy, gx, iy, ix
    # Smooth rock mask so Voronoi seams from nearest-shore indexing disappear.
    rock = xp.gaussian_filter(rock, 150.0 / px)

    def u(f: np.ndarray) -> Any:
        return 0.5 + 0.5 * X.tanh(xp.dev(f) / 1.1)

    sh = X.clip(xp.dev(shel), 0.0, 1.0)
    W = (P["reef_w_min"] + (P["reef_w_max"] - P["reef_w_min"]) * u(nW)) * (0.55 + 0.9 * sh)
    zf = P["reef_flat_min"] + (P["reef_flat_max"] - P["reef_flat_min"]) * u(nF)
    zd = P["reef_drop_min"] + (P["reef_drop_max"] - P["reef_drop_min"]) * u(nD)
    zdeep = (
        P["sea_deep_min"]
        + 0.35 * (P["sea_deep_max"] - P["sea_deep_min"]) * u(nB)
        + 0.65 * (P["sea_deep_max"] - P["sea_deep_min"]) * smoothstep(400.0, 2500.0, d)
    )
    harb_d = xp.dev(harb)
    c0 = 2.0 * (P["reef_cover"] - 0.5)
    Rw = (
        smoothstep(-0.25 - c0, 0.25 - c0, xp.dev(nP))
        * (1.0 - rock)
        * (1.0 - xp.dev(gap))
        * (1.0 - smoothstep(0.1, 0.5, harb_d))
    )
    sw = P["sea_shelf_w"] * (1.0 - 0.6 * rock) * (0.6 + 0.8 * u(nW)) * (0.3 + 1.4 * sh)
    z_nr = (
        0.15
        + (P["sea_shelf_d"] - 0.15) * X.clip(d / sw, 0.0, 1.0) ** 0.85
        + (zdeep - P["sea_shelf_d"]) * smoothstep(sw, sw + 220.0, d)
        + P["sea_rock_d"] * rock * (1.0 - X.exp(-d / 50.0))
    )
    fw = P["reef_front_w"]
    z_r = (
        0.15
        + (zf - 0.15) * smoothstep(0.0, 50.0, d)
        - 0.5 * (zf - 0.25) * smoothstep(W - 60.0, W - 10.0, d)
        + (zd - 0.5 * (zf + 0.25)) * smoothstep(W - 10.0, W + fw, d)
        + (zdeep - zd) * smoothstep(W + fw, W + fw + 450.0, d)
    )
    depth = Rw * z_r + (1.0 - Rw) * z_nr
    del z_r, z_nr, W, zf, zd, sw
    depth = X.maximum(depth, harb_d * P["isl_harbour_depth"] * (1.0 - X.exp(-d / 35.0)))
    depth += 10.0 * smoothstep(1500.0, 4000.0, d)
    ocf = oc.astype(np.float64)
    depth = xp.gaussian_filter(depth * ocf, 10.0) / X.maximum(xp.gaussian_filter(ocf, 10.0), 1e-6)
    out = X.where(oc, -depth, hd)
    return xp.host(out), xp.host(Rw)


def fill_sea_pits(
    h: np.ndarray,
    ocean: np.ndarray,
    keep: np.ndarray | None = None,
) -> np.ndarray:
    """Fill closed depressions in the sea floor up to their sill from the map edges."""
    ny, nx = h.shape
    edge = np.zeros(h.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    z = np.where(ocean, h, np.maximum(h, 1.0)).astype(np.float64)
    hf, _, _ = priority_flood(z.ravel(), (edge & ocean).ravel(), ny, nx, 1e-5)
    hf = hf.reshape(h.shape)
    m = ocean if keep is None else ocean & ~keep
    return np.where(m, np.minimum(hf, -0.15), h)


@xp.stage
def beach_faces(
    h: np.ndarray,
    ocean: np.ndarray,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Grade low shores smoothly onto a beach face rising ``beach_slope`` from
    0.25 m at the waterline, fading out between ``beach_h0`` and ``beach_h``."""
    X = xp.np
    hd = xp.dev(h)
    oc = xp.dev(ocean)
    d = xp.edt(~oc) * PX_FINE
    ramp = 0.25 + P["beach_slope"] * d
    t = X.clip((hd - P["beach_h0"]) / (P["beach_h"] - P["beach_h0"]), 0.0, 1.0)
    lower = X.maximum(hd - X.maximum(ramp, X.minimum(hd, 0.25)), 0.0) * (1.0 - t * t * (3.0 - 2.0 * t))
    return xp.host(X.where(oc, hd, hd - lower))


def _tilt_hollows(
    out: np.ndarray,
    h: np.ndarray,
    ocean: np.ndarray,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Give flat-filled hollows among steep slopes a gently rising valley-head
    floor from their outlet instead of a flat disc on a hillside."""
    n = h.shape[0]
    pit = (out - h > 0.2) & ~ocean
    lab, _ = ndimage.label(pit, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndimage.find_objects(lab)):
        if sl is None:
            continue
        y0, y1 = max(0, sl[0].start - 6), min(n, sl[0].stop + 6)
        x0, x1 = max(0, sl[1].start - 6), min(n, sl[1].stop + 6)
        m = lab[y0:y1, x0:x1] == i + 1
        if m.sum() < 30:
            continue
        hw = h[y0:y1, x0:x1]
        ring = ndimage.binary_dilation(m, iterations=5) & ~m
        gy, gx = np.gradient(hw, PX_FINE)
        if float(np.median(np.hypot(gx, gy)[ring])) < 0.15:
            continue
        ow = out[y0:y1, x0:x1]
        if float(ow[m].std()) > 0.3:
            continue
        lvl = float(ow[m].min())
        rr = np.where(ring & (hw <= lvl + 1.0))
        if rr[0].size == 0:
            continue
        mk = np.ones(m.shape, bool)
        mk[rr] = False
        dist = ndimage.distance_transform_edt(mk) * PX_FINE
        cap = ndimage.maximum_filter(hw, size=9)
        new = np.minimum(lvl + P["land_pit_grad_hill"] * dist, cap)
        new = ndimage.gaussian_filter(new, 4.0) + 0.5 * (hw - ndimage.gaussian_filter(hw, 3.0))
        ow[m] = np.maximum(ow[m], new[m])
    return out


def fill_land_pits(
    h: np.ndarray,
    ocean: np.ndarray,
    keep: np.ndarray | None,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Fill closed land depressions with a gentle outlet slope, keeping *keep*
    (craters, dolines) intact and tilting filled hollows on steep hillsides."""
    n = h.shape[0]
    hf, _, _ = priority_flood(h.ravel(), ocean.ravel(), n, n, P["land_pit_grad"] * PX_FINE)
    hf = hf.reshape(h.shape)
    out = np.where(ocean, h, hf)
    if keep is not None:
        out = np.where(keep, h, out)
    return _tilt_hollows(out, h, ocean, P)


def soften_steep(
    h: np.ndarray,
    ocean: np.ndarray,
    keep: np.ndarray,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Scale down over-steep relief (> ``soften_deg``) around its local mean
    before the hard slope cap so fewer planar faces and knife crests form."""
    land = ~ocean
    s_t = math.tan(math.radians(P["soften_deg"]))
    for _ in range(int(P["soften_iter"])):
        gy, gx = np.gradient(ndimage.gaussian_filter(h, 3.0), PX_FINE)
        f = np.clip(s_t / np.maximum(np.hypot(gx, gy), 1e-6), 0.5, 1.0)
        del gy, gx
        f = ndimage.gaussian_filter(ndimage.minimum_filter(f, 9), 8.0)
        f = np.where(land & ~keep, f, 1.0)
        m = ndimage.gaussian_filter(h, P["soften_sm"] / PX_FINE)
        h = np.where(land, np.maximum(np.minimum(m + (h - m) * f, h + P["soften_raise"]), np.minimum(h, 0.3)), h)
        del f, m
    return h


def _sink_specks(
    h: np.ndarray,
    ocean: np.ndarray,
    max_h: float = 1.0,
    max_area: float = 5e4,
) -> tuple[np.ndarray, np.ndarray]:
    """Sink tiny low sand specks (< *max_h* m and < *max_area* m^2) to -0.6 m."""
    land = ~ocean & (h >= 0)
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    if nl == 0:
        return h, ocean
    ids = np.arange(1, nl + 1)
    hmax = np.asarray(ndimage.maximum(h, lab, ids))
    size = np.bincount(lab.ravel(), minlength=nl + 1)[1:] * PX_FINE ** 2
    sink = np.concatenate([[False], (hmax < max_h) & (size < max_area)])
    m = sink[lab]
    return np.where(m, -0.6, h), ocean | m


def islets_mask(
    h: np.ndarray,
    ocean: np.ndarray,
    exclude: np.ndarray,
    max_h: float,
) -> np.ndarray:
    """Islands biome layer mask: small, low islands (<= *max_h*, < 3 km^2) not
    touching *exclude*."""
    land = ~ocean & (h >= 0)
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    if nl == 0:
        return np.zeros(h.shape, bool)
    ids = np.arange(1, nl + 1)
    hmax = np.asarray(ndimage.maximum(h, lab, ids))
    size = np.bincount(lab.ravel(), minlength=nl + 1)[1:] * PX_FINE ** 2
    bad = np.asarray(ndimage.maximum(exclude, lab, ids)) > 0
    ok = np.concatenate([[False], (hmax <= max_h) & (size < 3e6) & ~bad])
    return ok[lab]
