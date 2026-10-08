"""The generation pipeline: layout -> evolution -> graded rivers -> valley
floors -> upsampling and fine erosion -> water -> export."""
import json
import math
import os

import numpy as np
from PIL import Image
from scipy import ndimage

from .common import PX_FINE, UPSAMPLE, log
from .evolve import evolve
from .kernels import priority_flood, flow_routing, valley_fill, thermal, hydraulic
from .layout import make_layout
from .noise import spectral_noise, smoothstep, brush
from .params import PARAMS
from .render import colorize, dbg_crop, write_png16
from .rivers import select_rivers, river_corridors, carve_rivers, fill_isolated_water


def generate(args, P):
    """Run the whole pipeline; `args` carries seed, size, water, drops, out, debug."""
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n = args.size
    assert (n - 1) % UPSAMPLE == 0, "--size must be 4k+1 (e.g. 2049, 4097)"
    nc = (n - 1) // UPSAMPLE + 1
    dxc = PX_FINE * UPSAMPLE
    rng = np.random.default_rng(args.seed)
    log(f"seed {args.seed}: {n}x{n} px = {(n - 1) * PX_FINE / 1000:.1f} km; coarse grid {nc}x{nc} @ {dxc:.0f} m")

    # 1. layout
    land_field, thr, ocean_c, U, K, h0, zones, wy, wx = make_layout(nc, rng, args.water, dxc, P)
    log(f"layout: sea {ocean_c.mean() * 100:.0f}%")

    # 2. evolution, then again with the major rivers pinned to graded profiles
    s_c = math.tan(math.radians(P["s_c_deg"]))
    n2 = min(P["steps_pinned"], P["steps"] - 1)
    hc, A, rcv, order = evolve(h0, ocean_c, U, K, zones["kd"], P["G"], s_c, dxc,
                               P["steps"] - n2, P["dt"], P["a_c"])
    rivers = select_rivers(hc, ocean_c, A, rcv, dxc, P)
    pinned, zpin = river_corridors(hc.shape, ocean_c, rivers, dxc, P)
    for r in rivers:
        log(f"  river: mouth A {r['A'][0] / 1e6:.0f} km^2, main stem {r['s'][-1] / 1000:.1f} km, "
            f"wet reach {r['L_w'] / 1000:.1f} km")
    hc[pinned] = zpin[pinned]
    hc, A, rcv, order = evolve(hc, ocean_c, U, K, zones["kd"], P["G"], s_c, dxc, n2, P["dt"], P["a_c"],
                               pinned=pinned, label="graded rivers")
    if args.debug:
        Image.fromarray(colorize(np.where(ocean_c, -20.0, hc), dxc)).save(f"{args.out}_dbg1_evolved.png")

    # 2b. alluvial valley floors
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), nc, nc, 1e-4)
    rcv, dr, Af = flow_routing(hf, ocean_c.ravel(), order, nc, nc, dxc)
    dmul = np.where(pinned, 0.0, 1.0).ravel()
    hv, filled = valley_fill(hf, ocean_c.ravel(), order, rcv, Af, dmul, P["fill_a_min"], P["fill_d"],
                             P["fill_exp"], P["fill_max"], P["fill_blend"])
    hc = hv.reshape(nc, nc)
    flat_c = np.maximum(filled.reshape(nc, nc), pinned.astype(np.float64))
    log(f"valley floors: {(filled > 0.99).mean() * 100:.0f}% of the map filled")
    if args.debug:
        Image.fromarray(colorize(np.where(ocean_c, -20.0, hc), dxc)).save(f"{args.out}_dbg1b_valleys.png")

    # 3. upsample + detail
    gi = np.linspace(0, nc - 1, n)
    yy, xx = np.meshgrid(gi, gi, indexing='ij')
    h = ndimage.map_coordinates(hc, [yy, xx], order=3, mode='nearest', prefilter=True)
    fpw = np.clip(ndimage.map_coordinates(flat_c, [yy, xx], order=1, mode='nearest'), 0.0, 1.0)
    # signed distance to the coarse coastline (m, + = sea), upsampled smoothly
    sd_c = (ndimage.distance_transform_edt(ocean_c) - ndimage.distance_transform_edt(~ocean_c)) * dxc
    sd = ndimage.map_coordinates(sd_c, [yy, xx], order=3, mode='nearest')
    del yy, xx
    coast_detail = spectral_noise(n, rng, beta=2.0, lmax=900 / PX_FINE, lmin=1.5)
    ocean = (sd + 22.0 * coast_detail) > 0.0
    del sd, coast_detail
    # tidy: drop specks
    ocean = ndimage.binary_opening(ocean, iterations=1)
    lab, nl = ndimage.label(~ocean, structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1))
    ocean |= np.isin(lab, np.where(sizes < 0.05e6 / PX_FINE ** 2)[0] + 1)
    del lab
    lab, nl = ndimage.label(ocean, structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1))
    keep = np.zeros(nl + 1, bool)
    keep[1:] = sizes >= min(sizes.max(), max(sizes.max() * 0.02, 1.0e6 / PX_FINE ** 2))
    ocean = keep[lab]
    del lab

    gy, gx = np.gradient(h, PX_FINE)
    slope = np.hypot(gx, gy)
    del gy, gx
    slope_s = ndimage.gaussian_filter(slope, 6)
    det = spectral_noise(n, rng, beta=2.3, lmax=500 / PX_FINE, lmin=1.2)
    rid = 1.0 - np.abs(spectral_noise(n, rng, beta=2.0, lmax=250 / PX_FINE, lmin=1.5))
    amp = (0.25 + 9.0 * np.clip(slope_s, 0, 0.9)) * (1.0 - 0.8 * fpw)
    h += amp * (0.6 * det + 0.8 * (rid - 0.5) * np.clip(slope_s * 2.5, 0, 1))
    del det, rid, slope, amp
    log("upsampled + detail")
    if args.debug:
        dbg_crop(h, ocean, f"{args.out}_dbg2_detail")

    # 4. erosion at 4 m/px; valley floors are kept as they are
    H = 100.0
    hn = h / H
    by, bx, bw = brush(3.0)
    nd = int(args.drops * n * n)
    hydraulic(hn, ocean, nd, args.seed, 80, 0.05, 6.0, 0.002, 0.3, 0.25, 0.012, 4.0, by, bx, bw)
    keep_w = smoothstep(0.3, 0.9, fpw)
    h = h * keep_w + hn * H * (1.0 - keep_w)
    del hn, keep_w
    log(f"hydraulic erosion: {nd:,} droplets")
    thermal(h, ocean, math.tan(math.radians(36)) * PX_FINE, 0.5, 10)
    log("thermal erosion")
    if args.debug:
        dbg_crop(h, ocean, f"{args.out}_dbg3_eroded")

    # 5. water
    d_sea = ndimage.distance_transform_edt(ocean) * PX_FINE
    h_sea = -(1.5 + 70.0 * (1.0 - np.exp(-d_sea / 1800.0)))
    h = np.where(ocean, np.minimum(h, h_sea), h)
    d_land = ndimage.distance_transform_edt(~ocean) * PX_FINE
    floor = np.minimum(0.4 + 0.004 * d_land, 3.0)
    h = np.where(ocean, h, np.maximum(h, floor))
    del d_sea, d_land, floor, h_sea
    h, n_wet = carve_rivers(h, ocean, rivers, rng, P)
    h = fill_isolated_water(h, ocean)
    h = ndimage.gaussian_filter(h, 0.6)
    h = fill_isolated_water(h, ocean)
    n_wet = int(((h < 0) & ~ocean).sum())
    log(f"water: rivers {n_wet * PX_FINE ** 2 / 1e6:.2f} km^2 of open water inland")

    # 6. export
    lo = math.floor(h.min() / 10.0) * 10.0
    hi = math.ceil(h.max() / 10.0) * 10.0
    png = f"{args.out}_heightmap.png"
    write_png16(png, h, lo, hi)
    land = h >= 0
    gy, gx = np.gradient(h, PX_FINE)
    s = np.hypot(gx, gy)[land]
    stats = {
        "file": png,
        "size_px": n,
        "map_side_km": (n - 1) * PX_FINE / 1000,
        "seed": args.seed,
        "import_settings": {"Minimum Height": lo, "Maximum Height": hi, "Water Level": 0},
        "land_fraction": round(float(land.mean()), 3),
        "height_m": {"min": round(float(h.min()), 1), "max": round(float(h.max()), 1),
                     "land_median": round(float(np.median(h[land])), 1)},
        "land_slope_share": {"<3%": round(float((s < 0.03).mean()), 3),
                             "<8%": round(float((s < 0.08).mean()), 3),
                             ">40%": round(float((s > 0.40).mean()), 3)},
        "river_water_km2": round(n_wet * PX_FINE ** 2 / 1e6, 2),
        "rivers": [{"mouth_area_km2": round(float(r["A"][0]) / 1e6, 1),
                    "wet_reach_km": round(r["L_w"] / 1000, 1)} for r in rivers],
        "params": {k: P[k] for k in P if P[k] != PARAMS[k]},
    }
    with open(f"{args.out}_settings.json", "w") as f:
        json.dump(stats, f, indent=2)
    step = max(1, n // 2048)
    small = h[::step, ::step]
    Image.fromarray(colorize(small, PX_FINE * step)).save(f"{args.out}_preview.png")
    c0 = n // 2 - 512
    Image.fromarray(colorize(h[c0:c0 + 1024, c0:c0 + 1024], PX_FINE)).save(f"{args.out}_preview_crop.png")
    log("written: " + ", ".join([png, f"{args.out}_preview.png", f"{args.out}_settings.json"]))
    print(json.dumps(stats, indent=2))
