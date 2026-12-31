"""Post-generation terrain diagnostics: plateau, islet pads, ridge, way round, and crest crossing."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import ndimage

from ..common import PX_FINE, UPSAMPLE
from ..grid_utils import largest_component
from ._common import _axial, _crest, _reach
from .ridge import _crest_block, _cut_off, _lowland_parts


def _downsampled_8m(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average 4 m heights to 8 m, apply light Gaussian smoothing, and return
    ``(H8, main_island_mask)`` (shared by :func:`round_report` and :func:`crest_crossing`)."""
    n = h.shape[0]
    m = (n - 1) // 2
    H = h[:2 * m, :2 * m].reshape(m, 2, m, 2).mean(axis=(1, 3))
    land = H >= 0
    H = np.where(land, np.maximum(ndimage.gaussian_filter(H, 1.0), 0.0), -1.0)
    if not land.any():
        return H, np.zeros(H.shape, bool)
    return H, largest_component(land, conn8=True)


def plateau_report(
    h: np.ndarray,
    ocean: np.ndarray,
    info: Mapping[str, Any] | None,
    px: float,
) -> dict[str, Any] | None:
    """Measure the plateau island on the final heights: area, peak height,
    access road grade, upper-height shares, and median slope on the top."""
    if info is None:
        return None
    s = 4
    m = info["land"][:ocean[::s, ::s].shape[0], :ocean[::s, ::s].shape[1]] & ~ocean[::s, ::s]
    if not m.any():
        return None
    hh = h[::s, ::s]
    gy, gx = np.gradient(hh, px * s)
    sl = np.hypot(gx, gy)
    top = float(hh[m].max())
    hi = m & (hh > 2.0 * top / 3.0)
    acc: float | None = None
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min() * 2, (ys.max() + 1) * 2, xs.min() * 2, (xs.max() + 1) * 2
    H8 = ndimage.gaussian_filter(h[2 * y0:2 * y1:2, 2 * x0:2 * x1:2], 1.0)
    sy, sx = info["site"][0] * 2 - y0, info["site"][1] * 2 - x0
    if 0 <= sy < H8.shape[0] and 0 <= sx < H8.shape[1]:
        shore = (H8 >= 0.0) & (H8 < 5.0)
        if shore.any() and _reach(H8, shore, 0.8, 2 * px)[sy, sx]:
            lo, hi_ = 0.02, 0.8
            for _ in range(12):
                mid = 0.5 * (lo + hi_)
                if _reach(H8, shore, mid, 2 * px)[sy, sx]:
                    hi_ = mid
                else:
                    lo = mid
            acc = round(hi_ * 100, 1)
    return {
        "km2": round(float(m.sum()) * (px * s) ** 2 / 1e6, 1),
        "top_m": round(top),
        "access_pct": acc,
        "above_half": round(float((hh[m] > top / 2.0).mean()), 2),
        "above_two_thirds": round(float(hi.sum() / m.sum()), 2),
        "slope_top_median_pct": round(float(np.median(sl[hi])) * 100, 1) if hi.any() else None,
    }


def pad_report(
    h: np.ndarray,
    ocean: np.ndarray,
    pads: Sequence[Mapping[str, Any]],
    px: float,
) -> list[dict[str, Any]]:
    """Measure each satellite island site on the final heights: mean slope
    within 150 m, distance to water, height, and island area."""
    out: list[dict[str, Any]] = []
    n = h.shape[0]
    half = (n - 1) * px / 2
    dwat: np.ndarray | None = None
    for p in pads:
        r = int(150.0 / px)
        y0, y1, x0, x1 = max(0, p["y"] - r), min(n, p["y"] + r + 1), max(0, p["x"] - r), min(n, p["x"] + r + 1)
        win = h[y0:y1, x0:x1]
        gy, gx = np.gradient(win, px)
        Y, X = np.mgrid[y0:y1, x0:x1]
        disc = np.hypot(Y - p["y"], X - p["x"]) * px <= 150.0
        if dwat is None:
            dwat = ndimage.distance_transform_edt(~ocean[::4, ::4]) * px * 4
        out.append(
            {
                "xy_m": [round(p["x"] * px - half), round(half - p["y"] * px)],
                "island_km2": round(p["km2"], 2),
                "built": p["built"],
                "radius_m": round(p["r"]),
                "height_m": round(float(h[p["y"], p["x"]]), 1),
                "slope150_pct": round(float(np.hypot(gx, gy)[disc].mean()) * 100, 1),
                "water_m": round(float(dwat[p["y"] // 4, p["x"] // 4])),
            }
        )
    return out


def round_report(
    h: np.ndarray,
    ocean: np.ndarray,
    zones: Mapping[str, Any],
    dxc: float,
    minor: float = 0.05,
    grid8: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Least road grade (8 m smoothed grid, crest zone blocked) at which the
    main island's lowland (< 30 m) forms one connected component."""
    del ocean, dxc
    H, main = _downsampled_8m(h) if grid8 is None else grid8
    block = _crest_block(H.shape, zones, 2 * PX_FINE, H)

    def parts(g: float) -> list[tuple[int, float]]:
        return _lowland_parts(H, main, block, 2 * PX_FINE, g, 30.0)[2]

    def one(ps: list[tuple[int, float]]) -> bool:
        return bool(ps) and ps[0][1] >= 0.7 and _cut_off(ps, minor) is None

    out: dict[str, Any] = {
        "round_grade_pct": None,
        "round_parts_8pct": [round(float(q), 3) for _, q in parts(0.08)[:3]],
    }
    prev = 0.005
    g = 0.40
    for g in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30, 0.40):
        if one(parts(g)):
            break
        prev = g
    else:
        return out
    lo, hi = prev, g
    for _ in range(6):
        mid = 0.5 * (lo + hi)
        if one(parts(mid)):
            hi = mid
        else:
            lo = mid
    out["round_grade_pct"] = round(hi * 100, 1)
    return out


def crest_crossing(
    h: np.ndarray,
    ocean: np.ndarray,
    zones: Mapping[str, Any],
    dxc: float,
    grid8: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Least road grade over the dividing ridge within its span (8 m smoothed grid)."""
    del ocean
    n = h.shape[0]
    m = (n - 1) // 2
    half = (n - 1) * PX_FINE / 2
    H, main = _downsampled_8m(h) if grid8 is None else grid8
    out: dict[str, Any] = {"crossing_pct": None, "crossing_xy_m": None}
    if not main.any():
        return out
    rd = zones["ridge"]
    s = dxc / (2 * PX_FINE)
    iy = np.clip((np.arange(m) / s).astype(int), 0, zones["d_sp"].shape[0] - 1)
    d_sp = zones["d_sp"][np.ix_(iy, iy)]
    a = _axial((m, m), zones["main"], 2 * PX_FINE)
    lo = -rd["lo_m"] + 600.0
    hi = rd["hi_m"] - 600.0
    span = main & (a > lo) & (a < hi)
    Hs = np.where(span, H, -1.0)
    A = span & (H < 30.0) & (d_sp > 300.0)
    B = span & (H < 30.0) & (d_sp < -300.0)
    if not A.any() or not B.any() or not _reach(Hs, A, 0.8, 2 * PX_FINE)[B].any():
        return out
    lo_g, hi_g = 0.01, 0.8
    for _ in range(12):
        mid = 0.5 * (lo_g + hi_g)
        if _reach(Hs, A, mid, 2 * PX_FINE)[B].any():
            hi_g = mid
        else:
            lo_g = mid
    out["crossing_pct"] = round(hi_g * 100, 1)
    both = _reach(Hs, A, hi_g, 2 * PX_FINE) & _reach(Hs, B, hi_g, 2 * PX_FINE) & (np.abs(d_sp) < 400.0)
    if both.any():
        k = int(np.argmax(np.where(both, H, -1.0)))
        ky, kx = divmod(k, m)
        out["crossing_xy_m"] = [round(kx * 2 * PX_FINE - half), round(half - ky * 2 * PX_FINE)]
        out["crossing_saddle_m"] = round(float(H[ky, kx]))
    return out


def ridge_report(
    h: np.ndarray,
    ocean: np.ndarray,
    zones: Mapping[str, Any],
    P: Mapping[str, Any],
) -> dict[str, Any]:
    """Summary of the main island's dividing ridge and satellite islands on a 16 m grid."""
    del P
    s = UPSAMPLE
    px = PX_FINE * s
    gy, gx = np.gradient(h, PX_FINE)
    slope = np.hypot(gx, gy)[::s, ::s]
    del gy, gx
    h16 = h[::s, ::s]
    land = (h16 >= 0) & ~ocean[::s, ::s]
    lab, n = ndimage.label(land, structure=np.ones((3, 3)))
    if n == 0:
        return {}
    sizes = np.bincount(lab.ravel())[1:]
    mid = lab == int(np.argmax(sizes)) + 1
    main = zones["main"]
    a = _axial(h16.shape, main, px)
    d_sp = zones["d_sp"][:h16.shape[0], :h16.shape[1]]
    own = mid & zones["main_land"][:h16.shape[0], :h16.shape[1]]
    length = float(a[own].max() - a[own].min())
    band = mid & (np.abs(d_sp) < 1500.0)
    a_bins, c, _ = _crest(h16, a, band, 100.0)
    high = np.isfinite(c) & (c >= 350.0)
    out: dict[str, Any] = {
        "island_length_km": round(length / 1000, 1),
        "crest_length_km": round(high.sum() * 0.1, 1),
        "crest_share": round(high.sum() * 100.0 / max(length, 1.0), 2),
        "crest_peak_m": round(float(c[np.isfinite(c)].max())),
        "ends_open": [bool(e) for e in zones["ridge"]["ends"]],
    }
    A = mid & (d_sp > 400.0) & (h16 < 80.0)
    B = mid & (d_sp < -400.0) & (h16 < 80.0)
    if high.any() and A.any() and B.any():
        a_lo, a_hi = a_bins[high].min() + 600.0, a_bins[high].max() + 100.0 - 600.0
        inner = np.isfinite(c) & (a_bins >= a_lo) & (a_bins + 100.0 <= a_hi)
        out["lowest_saddle_m"] = round(float(c[inner].min())) if inner.any() else None

    lowf = slope < 0.03
    sideA, sideB = mid & (d_sp > 0), mid & (d_sp <= 0)
    sg = main["sig"]
    out["flat_lt3pct_side"] = {
        ("steep" if sg > 0 else "broad"): round(float(lowf[sideA].mean()), 3),
        ("broad" if sg > 0 else "steep"): round(float(lowf[sideB].mean()), 3),
    }
    out["main_km2"] = round(float(mid.sum()) * px * px / 1e6, 1)
    others: list[dict[str, Any]] = []
    for i in np.argsort(-sizes):
        if i == int(np.argmax(sizes)):
            continue
        area = sizes[i] * px * px / 1e6
        if area < 0.3:
            break
        m = lab == i + 1
        fl, nf = ndimage.label(m & (slope < 0.05))
        big = int(np.bincount(fl.ravel())[1:].max()) if nf else 0
        others.append(
            {
                "km2": round(area, 1),
                "flat_lt3pct": round(float(lowf[m].mean()), 3),
                "largest_flat_ha": round(big * px * px / 1e4, 1),
                "top_m": round(float(h16[m].max())),
            }
        )
    out["other_islands"] = others
    return out
