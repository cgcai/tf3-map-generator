"""Realistic civil-engineering terrain grading for steep industry pads and town spurs."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from tf3map.common import PX_FINE
from tf3map.render import colorize

from .config import C
from .geometry import IND_GEOM
from .grid import log
from .terrain import Terrain


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _progressive_ramp(
    d: np.ndarray,
    d0: float,
    r_toe: float,
    s0: float | np.ndarray,
    s1: float | np.ndarray,
    d_steep: float,
    w_steep: float,
) -> np.ndarray:
    """C1 height envelope above pad: flat for ``d <= d0``, quadratic toe fillet of
    radius *r_toe* into slope *s0*, then smoothly steepening to *s1* past *d_steep*
    so cut/fill banks daylight cleanly even against 45-55 deg tropical hills
    without ever creating vertical cliffs or clipping the grading window."""
    u = np.maximum(d - d0, 0.0)
    base = np.where(u < r_toe, (u * u) / (2.0 * r_toe), u - 0.5 * r_toe)
    v = np.maximum(u - d_steep, 0.0)
    extra = np.where(v < w_steep, (v * v) / (2.0 * w_steep), v - 0.5 * w_steep)
    return s0 * base + (s1 - s0) * extra


def _smin(a: np.ndarray, b: np.ndarray, k: np.ndarray) -> np.ndarray:
    """C1 polynomial smooth minimum with spatially varying smoothing height ``k >= 0``."""
    h = np.where(k > 1e-5, np.maximum(k - np.abs(a - b), 0.0), 0.0)
    return np.minimum(a, b) - np.where(k > 1e-5, (h * h) / (4.0 * np.maximum(k, 1e-5)), 0.0)


def _smax(a: np.ndarray, b: np.ndarray, k: np.ndarray) -> np.ndarray:
    """C1 polynomial smooth maximum with spatially varying smoothing height ``k >= 0``."""
    h = np.where(k > 1e-5, np.maximum(k - np.abs(a - b), 0.0), 0.0)
    return np.maximum(a, b) + np.where(k > 1e-5, (h * h) / (4.0 * np.maximum(k, 1e-5)), 0.0)


def grade_sites(
    T: Terrain,
    towns: Sequence[Mapping[str, Any]],
    industries: Sequence[Mapping[str, Any]],
    out_prefix: str,
) -> tuple[int, int]:
    """Perform realistic civil-engineering terrain grading on the 4 m heightmap
    under any steep industry pad (and steep town spur) so TF3's EQUAL terrain
    alignment never carves 90-degree vertical cliffs (notably ``forest``, whose
    game ``mesh_greater``/``mesh_less`` skirt is 0 m).

    Writes the graded 16-bit heightmap (``<out>_heightmap.png``) and preview
    (``<out>_preview.png``) using the map's exact existing import Min/Max, and
    updates ``T.hf``, ``T.h``, ``T.s16``, and ``T.slope`` in place."""
    hf = T.hf.astype(np.float64).copy()
    hf0 = hf.copy()
    n = T.n
    lo = float(T.settings["import_settings"]["Minimum Height"])
    hi = float(T.settings["import_settings"]["Maximum Height"])
    graded_inds = 0
    graded_towns = 0

    log("\nrealistic site grading (--grade): checking 4 m footprints against TF3 terrain alignment meshes")

    # 1. Land industries: grade any steep pad (or any non-flat zero-skirt `forest` pad)
    for it in industries:
        tag = it["tag"]
        geom = IND_GEOM.get(tag)
        if not geom or geom.get("water"):
            continue
        x0, x1, y0, y1 = geom["eq"]
        ex, ey = geom["ent"]
        cx0, cx1 = geom["cross_x"]
        zero_skirt = bool(geom.get("zero_skirt", False))
        wx0, wy0, a = float(it["x"]), float(it["y"]), float(it["angle"])
        ca, sa = math.cos(a), math.sin(a)

        # Pad local box covering mesh_equal + street + street_cross + 8 m margin
        px0 = min(x0, cx0) - 8.0
        px1 = max(x1, cx1) + 8.0
        py0 = min(y0, ey) - 10.0
        py1 = y1 + 8.0

        # Large window (520 m margin) so cut/fill envelopes always daylight well inside
        rad_m = max(abs(px0), abs(px1), abs(py0), abs(py1)) + 520.0
        c0 = int(round((wx0 + T.half) / PX_FINE))
        r0 = int(round((T.half - wy0) / PX_FINE))
        rp = int(math.ceil(rad_m / PX_FINE))
        r1, r2 = max(0, r0 - rp), min(n, r0 + rp + 1)
        c1, c2 = max(0, c0 - rp), min(n, c0 + rp + 1)

        sub = hf[r1:r2, c1:c2]
        sub0 = hf0[r1:r2, c1:c2]
        rr, cc = np.indices(sub.shape, dtype=np.float64)
        wx = (c1 + cc) * PX_FINE - T.half - wx0
        wy = T.half - (r1 + rr) * PX_FINE - wy0
        lx = wx * ca + wy * sa
        ly = -wx * sa + wy * ca

        # Signed distance to rounded pad box (r_corner = 14 m)
        rc = 14.0
        hx, hy = 0.5 * (px1 - px0) - rc, 0.5 * (py1 - py0) - rc
        mx, my = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
        qx = np.abs(lx - mx) - max(hx, 1.0)
        qy = np.abs(ly - my) - max(hy, 1.0)
        d_pad = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - rc

        in_pad = (d_pad <= 0.0) & (sub0 >= 0.5)
        if not in_pad.any():
            continue
        pad_vals = sub[in_pad]
        dh_before = float(pad_vals.max() - pad_vals.min())
        gy_s, gx_s = np.gradient(sub, PX_FINE)
        s_pad_max = float(np.hypot(gx_s, gy_s)[in_pad].max())

        thresh_dh = 1.5 if zero_skirt else 3.8
        thresh_s = 0.07 if zero_skirt else 0.12
        if dh_before <= thresh_dh and s_pad_max <= thresh_s:
            continue

        # Balanced cut-and-fill elevation (35th pct for hillside zero-skirt pads
        # so the front cross-street sits close to the valley floor; 45th elsewhere)
        h_pad = float(np.percentile(pad_vals, 35 if zero_skirt else 45))
        h_pad = max(h_pad, max(2.2, float(pad_vals.min()) + 0.5))

        # Subtle organic contour modulation on cut/fill repose slopes
        ang_local = np.arctan2(ly - my, lx - mx)
        mod = 1.0 + 0.06 * np.sin(3.0 * ang_local + 0.7 * a) + 0.04 * np.cos(5.0 * ang_local - 1.1)
        h_cut = h_pad + _progressive_ramp(d_pad, 2.0, 18.0, 0.68 * mod, 1.15 * mod, 55.0, 45.0)
        h_fill = h_pad - _progressive_ramp(d_pad, 2.0, 18.0, 0.55 * mod, 0.92 * mod, 55.0, 45.0)
        k_smooth = 4.0 * _smoothstep(2.0, 22.0, d_pad)

        h_new = _smin(sub, h_cut, k_smooth)
        h_new = _smax(h_new, h_fill, k_smooth)
        w_core = 1.0 - _smoothstep(-2.0, 4.0, d_pad)
        h_new = h_new * (1.0 - w_core) + h_pad * w_core

        # Gentle <= 9% road-exit aprons: front -Y AND open +/-X cross-street snap ends
        aprons = [(ey - ly, np.abs(lx - ex), ex, ey - 65.0)]
        if (cx1 - cx0) > 10.0:
            aprons += [
                (cx0 - lx, np.abs(ly - ey), cx0 - 65.0, ey),
                (lx - cx1, np.abs(ly - ey), cx1 + 65.0, ey),
            ]
        for idx_ap, (exit_dist, lat_dist, fx_l, fy_l) in enumerate(aprons):
            tx_w, ty_w = wx0 + fx_l * ca - fy_l * sa, wy0 + fx_l * sa + fy_l * ca
            h_far = float(
                hf[
                    int(np.clip(round((T.half - ty_w) / PX_FINE), 0, n - 1)),
                    int(np.clip(round((tx_w + T.half) / PX_FINE), 0, n - 1)),
                ]
            )
            if h_far >= 1.5 and (idx_ap == 0 or abs(h_far - h_pad) <= 14.5):
                dh_ramp = float(np.clip(h_far - h_pad, -5.8, 5.8))
                t_ex = np.clip(exit_dist / 65.0, 0.0, 1.0)
                h_road = h_pad + dh_ramp * t_ex
                w_ex = (
                    _smoothstep(-2.0, 8.0, exit_dist)
                    * (1.0 - _smoothstep(42.0, 72.0, exit_dist))
                    * (1.0 - _smoothstep(12.0, 38.0, lat_dist))
                )
                h_new = h_new * (1.0 - w_ex) + h_road * w_ex

        # Window-edge fail-safe taper (guarantees zero step at r1/r2/c1/c2)
        d_win = (
            np.minimum(
                np.minimum(rr, sub.shape[0] - 1 - rr),
                np.minimum(cc, sub.shape[1] - 1 - cc),
            )
            * PX_FINE
        )
        win_w = _smoothstep(8.0, 72.0, d_win)

        # Coastal protection: strictly preserve water (sub0 < 0) and taper near shore
        wet_sub = sub0 < 0.0
        if wet_sub.any():
            d_wet = ndimage.distance_transform_edt(~wet_sub) * PX_FINE
            dry_w: float | np.ndarray = _smoothstep(4.0, 22.0, d_wet)
        else:
            dry_w = 1.0
        h_out = sub + (dry_w * win_w) * (h_new - sub)
        h_out = np.where(wet_sub, sub0, np.maximum(h_out, np.minimum(sub0, 0.8)))

        hf[r1:r2, c1:c2] = h_out
        graded_inds += 1
        pad_after = h_out[in_pad]
        gy_a, gx_a = np.gradient(h_out, PX_FINE)
        band = (d_pad >= -2.0) & (np.abs(h_out - sub0) > 0.35) & ~wet_sub
        s_after_deg = float(math.degrees(math.atan(np.hypot(gx_a, gy_a)[band].max()))) if band.any() else 0.0
        log(
            f"  graded {it.get('name', tag):<30} pad dH {dh_before:5.1f} -> {pad_after.max() - pad_after.min():4.1f} m "
            f"(h_pad={h_pad:5.1f} m, max bank slope {s_after_deg:4.1f} deg)"
        )

    # 2. Towns on steep spurs: ease any > 30% cliff spur poking inside the 160 m town core
    for t in towns:
        wx0, wy0 = float(t["x"]), float(t["y"])
        c0 = int(round((wx0 + T.half) / PX_FINE))
        r0 = int(round((T.half - wy0) / PX_FINE))
        rp = int(math.ceil(520.0 / PX_FINE))
        r1, r2 = max(0, r0 - rp), min(n, r0 + rp + 1)
        c1, c2 = max(0, c0 - rp), min(n, c0 + rp + 1)

        sub = hf[r1:r2, c1:c2]
        sub0 = hf0[r1:r2, c1:c2]
        rr, cc = np.indices(sub.shape, dtype=np.float64)
        wx = (c1 + cc) * PX_FINE - T.half - wx0
        wy = T.half - (r1 + rr) * PX_FINE - wy0
        dist = np.hypot(wx, wy)
        in_core = (dist <= 160.0) & (sub0 >= 0.5)
        if not in_core.any():
            continue
        gy_s, gx_s = np.gradient(sub, PX_FINE)
        s_sub = np.hypot(gx_s, gy_s)
        max_s = float(s_sub[in_core].max())
        p95_s = float(np.percentile(s_sub[in_core], 95))
        if max_s <= 0.30 and p95_s <= 0.16:
            continue

        # Fit a gentle plane (capped <= 2.5%, strictly below town flat_s=4%) over the dry town core
        A = np.column_stack([np.ones(int(in_core.sum())), wx[in_core], wy[in_core]])
        coef, *_ = np.linalg.lstsq(A, sub[in_core], rcond=None)
        plane_g = math.hypot(coef[1], coef[2])
        if plane_g > 0.025:
            sc = 0.025 / plane_g
            coef[1] *= sc
            coef[2] *= sc
        h_plane = np.maximum(coef[0] + coef[1] * wx + coef[2] * wy, 1.5)

        d_edge = np.maximum(dist - 155.0, 0.0)
        h_cut = h_plane + _progressive_ramp(d_edge, 0.0, 24.0, 0.65, 1.15, 60.0, 50.0)
        h_fill = h_plane - _progressive_ramp(d_edge, 0.0, 24.0, 0.52, 0.90, 60.0, 50.0)
        k_sm = 5.0 * _smoothstep(0.0, 28.0, d_edge)
        h_new = _smax(_smin(sub, h_cut, k_sm), h_fill, k_sm)

        d_win = (
            np.minimum(
                np.minimum(rr, sub.shape[0] - 1 - rr),
                np.minimum(cc, sub.shape[1] - 1 - cc),
            )
            * PX_FINE
        )
        win_w = _smoothstep(8.0, 72.0, d_win)

        wet_sub = sub0 < 0.0
        if wet_sub.any():
            d_wet = ndimage.distance_transform_edt(~wet_sub) * PX_FINE
            dry_w = _smoothstep(12.0, 64.0, d_wet)
        else:
            dry_w = 1.0
        h_out = sub + (dry_w * win_w) * (h_new - sub)
        h_out = np.where(wet_sub, sub0, np.maximum(h_out, np.minimum(sub0, 0.8)))

        gy_a, gx_a = np.gradient(h_out, PX_FINE)
        s_out = np.hypot(gx_a, gy_a)
        max_sa = float(s_out[in_core].max())
        if max_sa >= max_s - 0.02:
            continue
        hf[r1:r2, c1:c2] = h_out
        graded_towns += 1
        log(f"  graded town {t['name']:<24} 160 m core max slope {max_s * 100:5.1f}% -> {max_sa * 100:4.1f}%")

    # Quantize to 16-bit PNG using the exact same import Min/Max and refresh T.hf
    hf_clip = np.clip(hf, lo, hi)
    u16 = np.round((hf_clip - lo) / (hi - lo) * 65535.0).astype(np.uint16)
    hm_path = f"{out_prefix}_heightmap.png"
    Image.fromarray(u16).save(hm_path)
    T.hf = lo + u16.astype(np.float32) * np.float32((hi - lo) / 65535.0)
    step = max(1, math.ceil((T.n - 1) / 2048))
    Image.fromarray(colorize(T.hf[::step, ::step], PX_FINE * step)).save(f"{out_prefix}_preview.png")
    gy4, gx4 = np.gradient(T.hf, PX_FINE)
    T.s16 = ndimage.uniform_filter(np.hypot(gx4, gy4), C + 1)
    T.h = ndimage.uniform_filter(T.hf, C + 1)[::C, ::C]
    T.slope = T.s16[::C, ::C]
    log(
        f"  graded {graded_inds} steep industry site(s) and {graded_towns} steep town spur(s); "
        f"wrote {hm_path} (import Min {lo:g}, Max {hi:g} unchanged)"
    )
    return graded_inds, graded_towns
