"""Theme-agnostic pipeline stages shared across all landscape themes.

Contains run initialization, coarse-to-fine upsampling/resampling, relief
exaggeration, alluvial valley floors, crest rounding, fine 4 m gully incision,
water finishing, triangle-face slope capping, terrain statistics, and export.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from . import xp
from .climates import get_climate
from .coast import fill_isolated_water, fill_isolated_water_host
from .common import PX_FINE, UPSAMPLE, log
from .evolve import evolve
from .kernels import (
    diffuse,
    edge_clamp_sweep,
    face_edge_bounds,
    flow_routing,
    hand,
    hydraulic,
    priority_flood,
    slope_limit,
    valley_fill,
)
from .noise import brush, shape_noise, smoothstep
from .render import center_crop_slice, colorize, dbg_crop, write_png16
from .themes.base import Theme, theme_params


def init_run(args: Any) -> tuple[int, int, float, np.random.Generator, bool]:
    """Validate grid size, create output directory, start CUDA prewarm, and
    return ``(n, nc, dxc, rng, cpu)``."""
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    n = int(args.size)
    if n < 1 + UPSAMPLE or (n - 1) % UPSAMPLE != 0:
        raise ValueError(f"--size must be 4k+1 and >= {1 + UPSAMPLE} (e.g. 2049, 4097), got {n}")
    nc = (n - 1) // UPSAMPLE + 1
    dxc = PX_FINE * UPSAMPLE
    rng = np.random.default_rng(args.seed)
    log(f"seed {args.seed}: {n}x{n} px = {(n - 1) * PX_FINE / 1000:.1f} km; coarse grid {nc}x{nc} @ {dxc:.0f} m")
    cpu = bool(getattr(args, "cpu", False))
    xp.prewarm(cpu)
    return n, nc, dxc, rng, cpu


@xp.stage
def upsample(
    n: int,
    hc: np.ndarray,
    flat_c: np.ndarray,
    K: np.ndarray,
    plat: np.ndarray,
    mtn: np.ndarray,
    w_det: np.ndarray,
    w_rid: np.ndarray,
    k_ratio: float,
    disp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coarse grid -> 4 m: cubic heights plus slope-scaled detail noise
    (shaped from *w_det* and *w_rid*) and bilinear zone fields."""
    X = xp.np
    # Shape noise first: FFTs need the most scratch memory.
    det = shape_noise(w_det, n, beta=2.3, lmax=500 / PX_FINE, lmin=1.2)
    rid = 1.0 - X.abs(shape_noise(w_rid, n, beta=2.0, lmax=250 / PX_FINE, lmin=1.5))
    nc = hc.shape[0]
    gi = xp.dev(np.linspace(0, nc - 1, n))
    co = X.empty((2, n, n))
    co[0] = gi[:, None]
    co[1] = gi[None, :]
    if disp is not None:
        dco = X.stack([xp.map_coordinates(disp[0], co, order=1), xp.map_coordinates(disp[1], co, order=1)])
        h = xp.map_coordinates(hc, co + dco, order=3)
        del dco
    else:
        h = xp.map_coordinates(hc, co, order=3)
    fpw = X.clip(xp.map_coordinates(flat_c, co, order=1), 0.0, 1.0)
    Kf = xp.host(xp.map_coordinates(K, co, order=1) * k_ratio)
    plat_f = xp.host(X.clip(xp.map_coordinates(plat, co, order=1), 0.0, 1.0))
    mtn_f = xp.host(X.clip(xp.map_coordinates(mtn, co, order=1), 0.0, 1.0))
    del co
    gy, gx = X.gradient(h, PX_FINE)
    slope = X.hypot(gx, gy)
    del gy, gx
    slope_s = xp.gaussian_filter(slope, 6)
    del slope
    amp = (0.25 + 9.0 * X.clip(slope_s, 0, 0.9)) * (1.0 - 0.8 * fpw)
    h += amp * (0.6 * det + 0.8 * (rid - 0.5) * X.clip(slope_s * 2.5, 0, 1))
    return xp.host(h), xp.host(fpw), Kf, plat_f, mtn_f, xp.host(slope_s)


@xp.stage
def resample(n: int, fields: Sequence[tuple[np.ndarray, int]]) -> list[np.ndarray]:
    """Resample coarse fields to ``n x n`` at 4 m: ``[(array, spline_order), ...]``."""
    nc = fields[0][0].shape[0]
    gi = xp.dev(np.linspace(0, nc - 1, n))
    co = xp.np.empty((2, n, n))
    co[0] = gi[:, None]
    co[1] = gi[None, :]
    return [xp.host(xp.map_coordinates(a, co, order=o)) for a, o in fields]


@xp.stage
def land_floor(h: np.ndarray, ocean: np.ndarray) -> np.ndarray:
    """Keep land at least 0.3 m above sea level, rising to 0.8 m by 250 m inland."""
    X = xp.np
    oc = xp.dev(ocean)
    hd = xp.dev(h)
    floor = X.minimum(0.3 + 0.002 * (xp.edt(~oc) * PX_FINE), 0.8)
    return xp.host(X.where(oc, hd, X.maximum(hd, floor)))


@xp.stage
def finish_water(h: np.ndarray, ocean: np.ndarray) -> np.ndarray:
    """Fill isolated pits below 0 m, smooth lightly, and fill again."""
    oc = xp.dev(ocean)
    hd = fill_isolated_water(xp.dev(h), oc)
    hd = fill_isolated_water(xp.gaussian_filter(hd, 0.6), oc)
    return xp.host(hd)


@xp.stage
def land_stats(h: np.ndarray) -> tuple[list[float], float]:
    """Share of land under 3% / 8% and over 40% slope, plus median land height."""
    X = xp.np
    hd = xp.dev(h)
    land = hd >= 0
    gy, gx = X.gradient(hd, PX_FINE)
    s = X.hypot(gx, gy)[land]
    shares = [
        round(float((s < 0.03).mean()), 3),
        round(float((s < 0.08).mean()), 3),
        round(float((s > 0.40).mean()), 3),
    ]
    return shares, round(float(X.median(hd[land])), 1)


def raise_relief(
    hc: np.ndarray,
    order: np.ndarray,
    rcv: np.ndarray,
    A: np.ndarray,
    mtn: np.ndarray,
    keep: np.ndarray,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Scale height above nearest drainage (HAND) by ``relief_k_hill`` / ``relief_k_mtn``."""
    if P["relief_k_hill"] == 1.0 and P["relief_k_mtn"] == 1.0:
        return hc
    hd = hand(hc.ravel(), order, rcv, A.ravel(), P["relief_a_ch"]).reshape(hc.shape)
    kk = 1.0 + (P["relief_k_hill"] - 1.0) * (1.0 - mtn) + (P["relief_k_mtn"] - 1.0) * mtn
    kk = np.where(keep, 1.0, kk)
    hc = hc + (kk - 1.0) * np.maximum(hd, 0.0)
    log(f"relief raised above the drainage: max {hc.max():.0f} m")
    return hc


def valley_floors(
    hc: np.ndarray,
    ocean_c: np.ndarray,
    held: np.ndarray,
    mtn: np.ndarray,
    P: Mapping[str, Any],
    dxc: float,
    dbg: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Backfill gentle non-mountain valleys on the coarse grid and relax seams."""
    ny, nx = hc.shape
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), ny, nx, 1e-4)
    rcv, dr, Af = flow_routing(hf, ocean_c.ravel(), order, ny, nx, dxc)
    relief = ndimage.maximum_filter(hc, size=2 * int(300 / dxc) + 1) - hc
    s_ch = (np.maximum(hf - hf[rcv], 0.0) / np.maximum(dr, 1.0)).reshape(ny, nx)
    gfac = smoothstep(P["fill_grad_hi"], P["fill_grad_lo"], ndimage.gaussian_filter(s_ch, 2.0))
    dcap = np.where(held, 0.0, P["fill_relief"] * relief * gfac * (1.0 - mtn) ** 2).ravel()
    hv, filled = valley_fill(
        hf,
        ocean_c.ravel(),
        order,
        rcv,
        Af,
        dcap,
        P["fill_a_min"],
        P["fill_d"],
        P["fill_exp"],
        P["fill_max"],
        P["fill_blend"],
    )
    inc = hv.reshape(ny, nx) - hf.reshape(ny, nx)
    hc = hf.reshape(ny, nx) + np.maximum(inc, ndimage.gaussian_filter(inc, 1.2))
    filled = filled.reshape(ny, nx)
    coef = np.where(filled > 0, 0.24, 0.0)
    diffuse(hc, ocean_c | held | (filled <= 0), coef, P["fill_relax"])
    flat_c = np.maximum(filled, held.astype(np.float64))
    log(f"valley floors: {(filled > 0.99).mean() * 100:.0f}% of the map filled")
    if dbg:
        Image.fromarray(colorize(hc, dxc)).save(f"{dbg}_dbg1b_valleys.png")
    flat_m = flat_c > 0.5
    seam = (
        ndimage.binary_dilation(flat_m, iterations=2)
        & ~ndimage.binary_erosion(flat_m, iterations=2)
        & ~ocean_c
    )
    hc = np.where(seam, ndimage.gaussian_filter(hc, 1.2), hc)
    return hc, flat_c


def fine_incision(
    h: np.ndarray,
    ocean: np.ndarray,
    fpw: np.ndarray,
    Kf: np.ndarray,
    slope_s: np.ndarray,
    plat_f: np.ndarray,
    P: Mapping[str, Any],
    args: Any,
) -> np.ndarray:
    """Fine 4 m fluvial gully incision with flat-floor protection and optional
    particle hydraulic erosion. *Kf* is scaled in place."""
    Kf *= 1.0 - smoothstep(0.2, 0.8, fpw)
    if args.debug:
        cs = center_crop_slice(h.shape)
        np.savez_compressed(
            f"{args.out}_dbg_prefine.npz",
            h=h[cs].astype(np.float32),
            ocean=ocean[cs],
            fpw=fpw[cs].astype(np.float32),
            Kf=Kf[cs].astype(np.float32),
            slope_s=slope_s[cs].astype(np.float32),
        )
    floor = h - np.clip(P["gully_d0"] + P["gully_d_slope"] * slope_s, 0.0, P["gully_d_max"])
    floor[ocean] = -1e9
    h, _, _, _ = evolve(
        h,
        ocean,
        np.zeros_like(h),
        Kf,
        P["kd_fine"],
        P["G_fine"],
        np.tan(np.radians(P["s_c_fine_deg"] + (P["plateau_cliff_deg"] - P["s_c_fine_deg"]) * plat_f)),
        PX_FINE,
        P["steps_fine"],
        P["dt_fine"],
        0.0,
        floor=floor,
        label="fine incision",
    )
    del floor
    if args.drops > 0:
        H = 100.0
        hn = h / H
        by, bx, bw = brush(3.0)
        nd = int(args.drops * h.shape[0] * h.shape[1])
        hydraulic(hn, ocean, nd, args.seed, 80, 0.05, 6.0, 0.0003, 0.3, 0.25, 0.012, 4.0, by, bx, bw)
        keep_w = smoothstep(0.3, 0.9, fpw)
        h = h * keep_w + hn * H * (1.0 - keep_w)
        del hn, keep_w
        log(f"hydraulic erosion: {nd:,} droplets")
    if args.debug:
        dbg_crop(h, ocean, f"{args.out}_dbg3_eroded")
    return h


@xp.stage
def round_crests(
    h: np.ndarray,
    ocean: np.ndarray,
    P: Mapping[str, Any],
    keep: np.ndarray | None = None,
    px: float = PX_FINE,
) -> np.ndarray:
    """Convexity-scaled lowering of knife-edge crests before fine incision."""
    k = float(P["crest_round_k"])
    if k <= 0.0 or P["crest_round_iter"] <= 0:
        return h
    X = xp.np
    hd = xp.dev(h).astype(X.float64)
    sig = P["crest_round_m"] / px
    t = X.clip((hd - P["crest_round_h0"]) / (P["crest_round_h1"] - P["crest_round_h0"]), 0.0, 1.0)
    w = X.where(xp.dev(ocean), 0.0, t * t * (3.0 - 2.0 * t))
    if keep is not None:
        w *= 1.0 - X.clip(2.0 * xp.gaussian_filter(xp.dev(keep).astype(X.float32), sig), 0.0, 1.0)
    for _ in range(int(P["crest_round_iter"])):
        conv = xp.gaussian_filter(hd, sig / 4.0) - xp.gaussian_filter(hd, sig)
        hd -= k * w * X.maximum(conv - P["crest_round_min"], 0.0)
    return xp.host(hd)


def slope_cap(
    h: np.ndarray,
    ocean: np.ndarray,
    steep: np.ndarray | None,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Enforce ``max_slope_deg`` (or ``karst_max_slope_deg`` inside *steep*)
    and fill any resulting isolated water pockets."""
    s_cap = np.full(h.shape, math.tan(math.radians(P["max_slope_deg"])), np.float32)
    if steep is not None:
        s_cap[steep] = math.tan(math.radians(P["karst_max_slope_deg"]))
    free = np.zeros(h.shape, np.bool_)
    h = np.ascontiguousarray(h, dtype=np.float64)
    if P["face_cap"]:
        slope_limit(h, free, s_cap, PX_FINE)
        Lx, Ly = face_edge_bounds(h, s_cap, PX_FINE)
        del s_cap, free
        max_sweeps = 400
        sweeps = 0
        rem = 0
        for i in range(max_sweeps):
            sweeps = i + 1
            rem = edge_clamp_sweep(h, Lx, Ly, i % 4)
            if rem == 0:
                break
        del Lx, Ly
        if rem > 0:
            log(f"face slope cap: {sweeps} sweeps (did not fully converge; {rem} cells lowered on last sweep)")
        else:
            log(f"face slope cap: {sweeps} sweeps")
        return fill_isolated_water_host(h, ocean)
    for _ in range(4):
        slope_limit(h, free, s_cap, PX_FINE)
        gy, gx = np.gradient(h, PX_FINE)
        bad = np.hypot(gx, gy) > 1.02 * s_cap
        del gy, gx
        if bad.mean() < 2e-4:
            break
        bad = ndimage.binary_dilation(bad)
        h[bad] = np.minimum(h[bad], ndimage.uniform_filter(h, 3)[bad])
    del s_cap, free
    return fill_isolated_water_host(h, ocean)


def export(
    args: Any,
    P: Mapping[str, Any],
    theme: Theme,
    h: np.ndarray,
    ocean: np.ndarray,
    fields: Mapping[str, Any],
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    """Write heightmap PNG, biome masks, hillshade previews, and settings JSON."""
    climate = get_climate(getattr(args, "climate", None) or theme.climates[0])
    n = args.size
    h_min = float(h.min())
    h_max = float(h.max())
    lo = math.floor(h_min / 10.0) * 10.0
    hi = math.ceil(h_max / 10.0) * 10.0
    if hi <= lo:
        hi = lo + 10.0
    png = f"{args.out}_heightmap.png"
    write_png16(png, h, lo, hi)
    land = h >= 0
    shares, median = land_stats(h)
    base = theme_params(theme)
    stats: dict[str, Any] = {
        "file": png,
        "size_px": n,
        "map_side_km": (n - 1) * PX_FINE / 1000,
        "seed": args.seed,
        "theme": theme.name,
        "climate": climate.name,
        "backend": xp.backend_name(),
        "import_settings": {"Minimum Height": lo, "Maximum Height": hi, "Water Level": 0},
        "land_fraction": round(float(land.mean()), 3),
        "height_m": {"min": round(h_min, 1), "max": round(h_max, 1), "land_median": median},
        "land_slope_share": dict(zip(("<3%", "<8%", ">40%"), shares)),
        **extra,
        "params": {k: P[k] for k in P if k not in base or P[k] != base[k]},
    }
    if climate.maps is not None and climate.write is not None:
        b, layers = climate.maps(h, ocean, fields, PX_FINE, P)
        climate.write(args.out, b, layers)
        stats["biome_share"] = {str(i): round(float((b == i).mean()), 3) for i in range(len(climate.biomes))}
    else:
        log(f"no biome masks for the {climate.title} climate yet")
    with open(f"{args.out}_settings.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    step = max(1, n // 2048)
    small = h[::step, ::step]
    Image.fromarray(colorize(small, PX_FINE * step)).save(f"{args.out}_preview.png")
    crop_sl = center_crop_slice(h.shape)
    Image.fromarray(colorize(h[crop_sl], PX_FINE)).save(f"{args.out}_preview_crop.png")
    log("written: " + ", ".join([png, f"{args.out}_preview.png", f"{args.out}_settings.json"]))
    print(json.dumps(stats, indent=2))
    return stats
