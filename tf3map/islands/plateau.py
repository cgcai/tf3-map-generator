"""Tilted limestone plateau island (Nusa Penida): footprint, tableland rebuild, and dolines."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import ndimage

from ..grid_utils import largest_component
from ..kernels import flow_routing, priority_flood
from ..noise import smoothstep, spectral_noise
from ._common import _rng


def plateau_spec(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    R: float,
    P: Mapping[str, Any],
) -> dict[str, Any]:
    """Limestone plateau island specification: outline, tilt azimuth, and initial top."""
    return dict(
        cx=float(cx),
        cy=float(cy),
        R=float(R),
        el=rng.uniform(1.0, 1.5),
        ang=rng.uniform(0, math.pi),
        tilt=rng.uniform(0, 2 * math.pi),
        h_low=rng.uniform(P["isl_plateau_h_low_min"], P["isl_plateau_h_low_max"]),
        h_high=rng.uniform(P["isl_plateau_h_high_min"], P["isl_plateau_h_high_max"]),
        seed=int(rng.integers(1 << 30)),
    )


def plateau_mask(
    shape: tuple[int, int],
    p: Mapping[str, Any],
    dxc: float,
    nz: np.ndarray | None = None,
) -> np.ndarray:
    """Bool footprint of the plateau island on a grid of spacing *dxc*."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    X, Y = xx * dxc - p["cx"], yy * dxc - p["cy"]
    ca, sa = math.cos(p["ang"]), math.sin(p["ang"])
    da = X * ca + Y * sa
    db = -X * sa + Y * ca
    e = (np.abs(da / (p["R"] * p["el"])) ** 2.6 + np.abs(db * p["el"] / p["R"]) ** 2.6) ** (1 / 2.6)
    if nz is not None:
        e = e + 0.12 * nz
    return e < 1.0


def _plateau_t(
    shape: tuple[int, int],
    mask: np.ndarray,
    p: Mapping[str, Any],
    dx: float,
) -> np.ndarray:
    """Normalised 0..1 coordinate across *mask* along the plateau's tilt direction."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    proj = (xx * dx - p["cx"]) * math.cos(p["tilt"]) + (yy * dx - p["cy"]) * math.sin(p["tilt"])
    pm = proj[mask]
    return np.clip((proj - pm.min()) / max(pm.max() - pm.min(), 1.0), 0.0, 1.0)


def plateau_table(
    hc: np.ndarray,
    ocean_c: np.ndarray,
    zones: Mapping[str, Any],
    dxc: float,
    P: Mapping[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Rebuild the limestone plateau island as a tilted tableland (Nusa Penida)
    after coarse evolution: lobed coast, down-tilt ramp, rolling karst top with
    dry valleys, sea cliffs on parts of the up-tilt rim, and a calmer town site."""
    pl = zones["plateau"]
    if pl is None:
        return hc, ocean_c, None
    pm0 = pl["mask"] & ~ocean_c
    if pm0.sum() < 50:
        return hc, ocean_c, None
    rng = _rng(seed, 0x9A7)
    nc = hc.shape[0]
    # Outline: smoothed and lobed, inside the plateau's own footprint.
    lob = spectral_noise(nc, rng, beta=2.6, lmax=1200 / dxc, lmin=180 / dxc, pad=1.3)
    f = ndimage.gaussian_filter(pm0 * 1.0, 150.0 / dxc) + P["plateau_lobe"] * lob
    room = ndimage.binary_dilation(pl["mask"], iterations=int(150.0 / dxc)) & ~(~ocean_c & ~pm0)
    land = (f > 0.5) & room
    if not land.any():
        return hc, ocean_c, None
    land = ndimage.binary_fill_holes(largest_component(land, conn8=False))
    oc = (ocean_c & ~land) | (pm0 & ~land)
    dco = ndimage.distance_transform_edt(land) * dxc
    r_eff = math.sqrt(land.sum() * dxc * dxc / math.pi)
    top_hi = min(rng.uniform(P["isl_plateau_top_min"], P["isl_plateau_top_max"]), 0.25 * r_eff)
    # Drainage of the evolved surface: dry valleys on top and down the ramp.
    sub = land | ndimage.binary_dilation(land, iterations=2)
    hloc = np.where(sub, hc, -1.0)
    hf, order, _ = priority_flood(hloc.ravel(), (~sub).ravel(), nc, nc, 1e-4)
    _, _, A = flow_routing(hf, (~sub).ravel(), order, nc, nc, dxc)
    A = A.reshape(hc.shape)
    vw = ndimage.gaussian_filter(smoothstep(0.03e6, 0.5e6, A) * land, 3.0)
    vw = np.clip(vw / max(float(vw.max()), 1e-6) * 1.6, 0.0, 1.0)
    # Tilted block: z = top * (1 - (1 - tl)^pw), ramp down-tilt, tableland up-tilt.
    yy, xx = np.mgrid[0:nc, 0:nc]
    ca, sa = math.cos(pl["tilt"]), math.sin(pl["tilt"])
    proj = (xx * dxc - pl["cx"]) * ca + (yy * dxc - pl["cy"]) * sa
    pmn, pmx = float(proj[land].min()), float(proj[land].max())
    L_t = max(pmx - pmn, 1.0)
    tl = np.clip((proj - pmn) / L_t, 0.0, 1.0)
    top_hi = min(top_hi, P["plateau_ramp"] * L_t / 1.8)
    pw = float(np.clip(P["plateau_ramp"] * L_t / top_hi, 1.6, 2.4))
    z_blk = top_hi * (1.0 - (1.0 - tl) ** pw)
    # Sea cliffs along parts of the up-tilted rim; dissected slopes elsewhere.
    rim_n = spectral_noise(nc, _rng(seed, 0x9A8), beta=2.6, lmax=1800 / dxc, lmin=350 / dxc, pad=1.3)
    rim_n /= float(rim_n[land].std()) + 1e-9
    up = smoothstep(0.65, 0.9, tl) * smoothstep(-0.6, 0.4, rim_n)
    # Town site: middle of the upper half, where the karst is calmer.
    s_e = P["isl_plateau_edge_low"] + (
        math.tan(math.radians(P["isl_plateau_cliff_deg"])) - P["isl_plateau_edge_low"]
    ) * up
    env0 = 2.0 + s_e * dco
    tab0 = land & (tl > 0.55) & (z_blk <= env0)
    dtab = ndimage.distance_transform_edt(tab0) if tab0.any() else dco
    cy, cx = np.unravel_index(int(np.argmax(dtab)), dtab.shape)
    calm = smoothstep(150.0, 450.0, np.hypot(yy - cy, xx - cx) * dxc)
    roll = spectral_noise(nc, rng, beta=2.8, lmax=1500 / dxc, lmin=350 / dxc, pad=1.3)
    roll /= roll[land].std() + 1e-9
    # Rolling karst on top, dry valleys deeper down the flank and cutting back into the rim.
    dv = P["plateau_dry_valley"] * (0.5 + 2.5 * (1.0 - tl) ** 1.5) * vw * (0.4 + 0.6 * calm)
    dv = dv + P["plateau_rim_valley"] * vw * (1.0 - smoothstep(0.0, 450.0, dco)) * (0.4 + 0.6 * calm)
    sg = 300.0 / dxc
    hs = ndimage.gaussian_filter(np.where(land, hc, 0.0), sg) / np.maximum(
        ndimage.gaussian_filter(land * 1.0, sg), 1e-3
    )
    rel = np.clip(hc - hs, -50.0, 40.0)
    z_tab = (
        z_blk
        + P["plateau_roll"] * roll * (0.3 + 0.7 * calm) * smoothstep(0.2, 0.6, tl)
        - dv
        + 0.35 * rel * (1.0 - smoothstep(0.3, 0.6, tl)) * smoothstep(0.0, 200.0, dco)
    )
    # Small coastal flat where the down-tilt flank meets the sea.
    down = 1.0 - smoothstep(0.15, 0.35, tl)
    z_flat = 1.5 + 0.02 * np.minimum(dco, 160.0) + P["plateau_ramp"] * np.maximum(dco - 160.0, 0.0)
    z_tab = np.where(down > 0, z_tab * (1.0 - down) + np.minimum(z_tab, z_flat) * down, z_tab)
    # Edges: sea cliffs up-tilt, steep dissected wooded slopes on the flanks.
    reach = np.maximum(top_hi * 0.85 / np.maximum(s_e, 0.05), 50.0)
    dis = (1.0 - up) * (1.0 - smoothstep(0.3, 1.0, dco / reach))
    z_edge = env0 + dis * (0.6 * rel - np.minimum(0.3 * top_hi * vw, 0.5 * (env0 - 2.0)))
    # Brink: rounded on the flanks, sharp at the cliffs.
    k = 6.0 + 30.0 * (1.0 - up)
    hh = np.clip(k - np.abs(z_tab - z_edge), 0.0, None) / k
    z = np.minimum(z_tab, z_edge) - hh * hh * k / 4.0
    out = np.where(land, np.maximum(z, 1.0), np.where(oc & pm0, -3.0, hc))
    # Low coast kept smooth at 4 m so gullies do not notch the shore.
    info = dict(
        top=float(top_hi),
        site=(int(cy), int(cx)),
        land=land,
        spur=land * smoothstep(20.0, 6.0, out),
        table=(land & (tl > 0.5) & (z_tab <= z_edge + 1.0)).astype(np.float64),
    )
    return out, oc, info


def dolines(
    h: np.ndarray,
    ocean: np.ndarray,
    table: np.ndarray,
    px: float,
    rng: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Cut irregular closed karst dolines/uvalas on the plateau top after fine incision.

    Returns ``(heights, keep)`` where *keep* marks hollows preserved from land pit fill.
    """
    del ocean
    n = h.shape[0]
    keep = np.zeros(h.shape, bool)
    cand = np.flatnonzero((table[::8, ::8] > 0.9).ravel())
    if cand.size == 0:
        return h, keep
    nd_ = int(rng.integers(P["plateau_dolines_min"], P["plateau_dolines_max"] + 1))
    placed: list[tuple[int, int]] = []
    for _ in range(40):
        if len(placed) >= nd_:
            break
        j = int(cand[rng.integers(cand.size)])
        cy, cx = divmod(j, table[::8, ::8].shape[1])
        cy, cx = cy * 8, cx * 8
        if any(math.hypot(cy - a, cx - b) * px < 300.0 for a, b in placed):
            continue
        R = rng.uniform(P["plateau_doline_r_min"], P["plateau_doline_r_max"])
        D = R * rng.uniform(0.15, 0.3)
        w = int(2.4 * R / px) + 2
        y0, y1, x0, x1 = max(0, cy - w), min(n, cy + w + 1), max(0, cx - w), min(n, cx + w + 1)
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        pn = spectral_noise(max(Y.shape), rng, beta=2.3, lmax=1.2 * R / px, lmin=12.0 / px)[:Y.shape[0], :Y.shape[1]]
        # One to three merged hollows (compound doline / uvala) with a soil-floored bottom.
        bowl = np.zeros(Y.shape)
        for k in range(int(rng.integers(1, 4))):
            Rk = R * (1.0 if k == 0 else rng.uniform(0.45, 0.8))
            ang = rng.uniform(0, 2 * math.pi)
            off = 0.0 if k == 0 else rng.uniform(0.5, 0.9) * R
            ky, kx = cy + off * math.sin(ang) / px, cx + off * math.cos(ang) / px
            th = np.arctan2(Y - ky, X - kx)
            irr = (
                1.0
                + 0.2 * np.cos(2 * th + rng.uniform(0, 6.3))
                + 0.12 * np.cos(3 * th + rng.uniform(0, 6.3))
                + 0.07 * np.cos(5 * th + rng.uniform(0, 6.3))
            )
            r = np.hypot(Y - ky, X - kx) * px / (Rk * irr) + 0.12 * pn
            bowl = np.maximum(bowl, D * (Rk / R) ** 0.7 * np.clip(1.0 - r * r, 0.0, None) ** 1.4)
        bm = 0.85 * float(bowl.max())
        bowl = np.where(bowl > bm, bm + 0.3 * (bowl - bm), bowl)
        win = h[y0:y1, x0:x1]
        win -= bowl
        keep[y0:y1, x0:x1] |= bowl > 0.3
        placed.append((cy, cx))
    return h, keep
