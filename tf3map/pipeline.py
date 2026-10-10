"""The generation pipeline: layout -> evolution -> graded rivers -> valley
floors -> upsampling and fine erosion -> water -> export.

The stages every theme can share are functions here (upsample, resample,
raise_relief, valley_floors, round_crests, fine_incision, land_floor,
finish_water, slope_cap, export); `generate_ria_coast` is the South China
ria coast theme (tf3map/themes/ria_coast.py) built from them.

Opt-in options (params.py; the defaults keep the v12 output): flow_random
(stochastic receivers in the coarse evolution: pass
flow_random=P["flow_random"], seed=... to evolve), crest_round_k (rounded
crests: call round_crests before fine_incision), face_cap (slope_cap holds
the cap on every triangle face)."""
import json
import math
import os

import numpy as np
from PIL import Image
from scipy import ndimage

from . import xp
from .climates import get_climate
from .common import PX_FINE, UPSAMPLE, log
from .evolve import evolve
from .kernels import (priority_flood, flow_routing, valley_fill, diffuse, hydraulic, slope_limit, hand,
                      face_edge_bounds, edge_clamp_sweep)
from .landforms import danxia, karst_islands, tower_karst
from .layout import make_layout
from .noise import white_noise, shape_noise, smoothstep, brush, spectral_noise
from .render import colorize, dbg_crop, write_png16
from .coast import transgress, build_delta, finish_river, open_diagonals, sea_from_contour, seabed
from .rivers import select_rivers, river_corridors, carve_rivers, fill_isolated_water


@xp.stage
def upsample(n, hc, flat_c, K, plat, mtn, w_det, w_rid, k_ratio, disp=None):
    """Coarse grid -> 4 m: cubic heights plus slope-scaled detail noise
    (shaped from the white-noise fields w_det, w_rid), bilinear zone fields.
    disp (2, nc, nc), coarse cells: the heights are sampled displaced by it.
    Returns heights, flat-floor weight, erodibility (x k_ratio), red-bed and
    mountain zones and the smoothed slope."""
    X = xp.np
    # the noise first: its FFTs need the most scratch memory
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
def resample(n, fields):
    """Coarse fields -> n x n at 4 m: [(array, spline order), ...] -> list."""
    nc = fields[0][0].shape[0]
    gi = xp.dev(np.linspace(0, nc - 1, n))
    co = xp.np.empty((2, n, n))
    co[0] = gi[:, None]
    co[1] = gi[None, :]
    return [xp.host(xp.map_coordinates(a, co, order=o)) for a, o in fields]


@xp.stage
def land_floor(h, ocean):
    """Land stays at least 0.3 m above the water plane, 0.8 m from 250 m
    inland, so coasts do not flood."""
    X = xp.np
    oc = xp.dev(ocean)
    hd = xp.dev(h)
    floor = X.minimum(0.3 + 0.002 * (xp.edt(~oc) * PX_FINE), 0.8)
    return xp.host(X.where(oc, hd, X.maximum(hd, floor)))


@xp.stage
def finish_water(h, ocean):
    """Fill isolated pits below 0 m, smooth slightly, fill again."""
    oc = xp.dev(ocean)
    h = fill_isolated_water(xp.dev(h), oc)
    h = fill_isolated_water(xp.gaussian_filter(h, 0.6), oc)
    return xp.host(h)


@xp.stage
def land_stats(h):
    """Share of land under 3% / 8% and over 40% slope, and the median land height."""
    X = xp.np
    h = xp.dev(h)
    land = h >= 0
    gy, gx = X.gradient(h, PX_FINE)
    s = X.hypot(gx, gy)[land]
    shares = [round(float((s < 0.03).mean()), 3), round(float((s < 0.08).mean()), 3),
              round(float((s > 0.40).mean()), 3)]
    return shares, round(float(X.median(h[land])), 1)


def raise_relief(hc, order, rcv, A, mtn, keep, P):
    """Height above the drainage network (A >= relief_a_ch) times
    relief_k_hill in the hills and relief_k_mtn in the range (zone weight
    `mtn`): in game a hill reads by its height next to houses and trees, and
    the shipped maps have ~1.5x the hill relief the evolution gives. Valley
    floors and plains have no such height and stay; so do the cells in
    `keep` (bool: sea, pinned river corridors, deltas). order, rcv, A (2-D,
    m^2): the routing the last evolution returned."""
    if P["relief_k_hill"] == 1.0 and P["relief_k_mtn"] == 1.0:
        return hc
    hd = hand(hc.ravel(), order, rcv, A.ravel(), P["relief_a_ch"]).reshape(hc.shape)
    kk = 1.0 + (P["relief_k_hill"] - 1.0) * (1.0 - mtn) + (P["relief_k_mtn"] - 1.0) * mtn
    kk = np.where(keep, 1.0, kk)
    hc = hc + (kk - 1.0) * np.maximum(hd, 0.0)
    log(f"relief raised above the drainage: max {hc.max():.0f} m")
    return hc


def valley_floors(hc, ocean_c, held, mtn, P, dxc, dbg=None):
    """Alluvial valley floors on the coarse grid: channels are backfilled by
    drainage area (fill_*), at most fill_relief of the local valley depth,
    and only where the channel is gentle and not in the range (zone weight
    `mtn`): steep and mountain valleys stay V-shaped (flat fills there made
    stepped puddles and dead-straight floors along D8 paths). The floors
    are then relaxed to a smooth surface and their seams with the hillsides
    rounded. `held` (bool): pinned cells (river corridors, deltas), no fill,
    counted as flat. Returns the heights and the flat-floor weight (0-1);
    dbg: output prefix for a preview."""
    ny, nx = hc.shape
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), ny, nx, 1e-4)
    rcv, dr, Af = flow_routing(hf, ocean_c.ravel(), order, ny, nx, dxc)
    relief = ndimage.maximum_filter(hc, size=2 * int(300 / dxc) + 1) - hc
    s_ch = (np.maximum(hf - hf[rcv], 0.0) / np.maximum(dr, 1.0)).reshape(ny, nx)
    gfac = smoothstep(P["fill_grad_hi"], P["fill_grad_lo"], ndimage.gaussian_filter(s_ch, 2.0))
    dcap = np.where(held, 0.0, P["fill_relief"] * relief * gfac * (1.0 - mtn) ** 2).ravel()
    hv, filled = valley_fill(hf, ocean_c.ravel(), order, rcv, Af, dcap, P["fill_a_min"], P["fill_d"],
                             P["fill_exp"], P["fill_max"], P["fill_blend"])
    # soften the floors' outline (it follows the D8 staircase of the paths)
    inc = hv.reshape(ny, nx) - hf.reshape(ny, nx)
    hc = hf.reshape(ny, nx) + np.maximum(inc, ndimage.gaussian_filter(inc, 1.2))
    filled = filled.reshape(ny, nx)
    # relax the filled floors to a smooth surface between the hillsides and
    # the rivers: removes the steps where fills of neighbouring valleys meet
    # (a harmonic surface has no pits, so drainage is unaffected)
    coef = np.where(filled > 0, 0.24, 0.0)
    diffuse(hc, ocean_c | held | (filled <= 0), coef, P["fill_relax"])
    flat_c = np.maximum(filled, held.astype(np.float64))
    log(f"valley floors: {(filled > 0.99).mean() * 100:.0f}% of the map filled")
    if dbg:
        Image.fromarray(colorize(hc, dxc)).save(f"{dbg}_dbg1b_valleys.png")
    # round off the 16 m cell outline where flat floors meet hillsides, so
    # it does not show as a staircase after upsampling
    flat_m = flat_c > 0.5
    seam = (ndimage.binary_dilation(flat_m, iterations=2) & ~ndimage.binary_erosion(flat_m, iterations=2)
            & ~ocean_c)
    hc = np.where(seam, ndimage.gaussian_filter(hc, 1.2), hc)
    return hc, flat_c


def fine_incision(h, ocean, fpw, Kf, slope_s, plat_f, P, args):
    """Fine fluvial incision at 4 m: a short stream-power + diffusion run
    cuts gullies and small valleys that follow the real drainage. Flat
    floors (weight fpw: valley floors, deltas, river corridors) get no
    erodibility, so gullies end in small fans at their edge instead of
    cutting into them. Gullies cut at most a slope-dependent depth (gully_*,
    slope_s: smoothed slope) below the given surface, so the macro landform
    (peaks, main valleys) stays as evolved; red beds (plat_f) keep cliffs
    up to plateau_cliff_deg. Then --drops particle erosion, off the floors.
    Kf (erodibility at 4 m) is scaled in place."""
    Kf *= 1.0 - smoothstep(0.2, 0.8, fpw)
    if args.debug:
        cy, cx = h.shape[0] // 2 - 512, h.shape[1] // 2 - 512
        cs = np.s_[cy:cy + 1024, cx:cx + 1024]
        np.savez_compressed(f"{args.out}_dbg_prefine.npz", h=h[cs].astype(np.float32), ocean=ocean[cs],
                            fpw=fpw[cs].astype(np.float32), Kf=Kf[cs].astype(np.float32),
                            slope_s=slope_s[cs].astype(np.float32))
    floor = h - np.clip(P["gully_d0"] + P["gully_d_slope"] * slope_s, 0.0, P["gully_d_max"])
    floor[ocean] = -1e9
    h, _, _, _ = evolve(h, ocean, np.zeros_like(h), Kf, P["kd_fine"], P["G_fine"],
                        np.tan(np.radians(P["s_c_fine_deg"] + (P["plateau_cliff_deg"] - P["s_c_fine_deg"]) * plat_f)),
                        PX_FINE, P["steps_fine"], P["dt_fine"],
                        0.0, floor=floor, label="fine incision")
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
def round_crests(h, ocean, P, keep=None, px=PX_FINE):
    """Rounded crests (deep tropical weathering) instead of pyramid peaks
    and knife-edge spurs: crest_round_iter times, wherever the surface
    (lightly smoothed, sigma/4, so detail noise and gullies do not count)
    stands more than crest_round_min above a Gaussian-smoothed copy (sigma
    crest_round_m), it is lowered by crest_round_k of that excess. Only
    convex ground is lowered, in proportion to its convexity: valleys,
    planar slopes and flats are untouched, and nothing is raised; a pyramid
    peak loses ~k * 1.25 * slope * sigma per iteration, a knife edge ~0.8x
    that. The lowering is a smooth field, so the surface texture survives.
    Off below crest_round_h0, full from crest_round_h1 (m), and in `keep`
    (bool, e.g. cliffs and craters that must stay sharp; faded over ~2
    sigma outside it). Grid-agnostic: px is the cell size (m), so it also
    works on the 16 m grid. A no-op (h returned as is) while crest_round_k
    is 0.

    Where: on the 4 m surface after upsampling and sea_from_contour, before
    fine_incision, so the gullies then cut into the rounded hills and keep
    their crisp interfluves (rounding after the incision blurs them).
    Returns float64 host heights."""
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


def slope_cap(h, ocean, steep, P):
    """No face steeper than max_slope_deg (the game's terrain textures are
    projected from above and stretch on steep faces): cliff tops and tower
    shoulders are trimmed, never raised. Inside `steep` (bool, already
    dilated, or None) the cap is karst_max_slope_deg instead: the look of
    tower karst is worth some stretch. Then water cut off from the sea is
    filled. h may be modified in place; returns float64 host heights.

    The 16-direction chamfer bounds the slope along each grid direction, so
    a corner rising at the cap in x and y at once still makes a face up to
    ~64 deg (55 deg cap). With face_cap = 1 every triangle face of every
    2x2 cell, either diagonal, is held to the cap: after the chamfer, each
    cell's budget is split into bounds on its x and y steps
    (face_edge_bounds) and the surface lowered to the largest one within
    them (edge_clamp_sweep; exact, so no greedy fix can run away down a
    slope). Concave creases and corners lose ~1-2 m, passed on up the
    capped slope above them (islands seed 5: land mean 0.35 m, 99th
    percentile 4 m; rough summits at the cap up to ~25 m)."""
    s_cap = np.full(h.shape, math.tan(math.radians(P["max_slope_deg"])), np.float32)
    if steep is not None:
        s_cap[steep] = math.tan(math.radians(P["karst_max_slope_deg"]))
    free = np.zeros(h.shape, np.bool_)
    h = np.ascontiguousarray(h, dtype=np.float64)
    if P["face_cap"]:
        slope_limit(h, free, s_cap, PX_FINE)
        Lx, Ly = face_edge_bounds(h, s_cap, PX_FINE)
        del s_cap, free
        for i in range(400):
            if edge_clamp_sweep(h, Lx, Ly, i % 4) == 0:
                break
        del Lx, Ly
        log(f"face slope cap: {i + 1} sweeps")
        return xp.host(fill_isolated_water(h, ocean))
    for _ in range(4):
        slope_limit(h, free, s_cap, PX_FINE)
        # the chamfer bounds each neighbour step; a ridge or cliff corner
        # rising at the cap in x and y at once still makes a steeper face:
        # trim those corners (lower only) and clamp again
        gy, gx = np.gradient(h, PX_FINE)
        bad = np.hypot(gx, gy) > 1.02 * s_cap
        del gy, gx
        if bad.mean() < 2e-4:
            break
        bad = ndimage.binary_dilation(bad)
        h[bad] = np.minimum(h[bad], ndimage.uniform_filter(h, 3)[bad])
    del s_cap, free
    return xp.host(fill_isolated_water(h, ocean))


def export(args, P, theme, h, ocean, fields, extra):
    """Write the outputs: <out>_heightmap.png (16-bit, range rounded out to
    10 m), <out>_settings.json (import settings, land and slope stats, the
    theme's `extra` stats, the params that differ from the theme's), the
    climate's biome image and layer masks from the 4 m `fields` (see
    tf3map/climates.py; tropical: "mtn", "plat", optional "volcano" and
    "islands" masks) and hillshade previews. Returns the stats (also
    printed)."""
    from .themes import theme_params        # not at the top: the themes import this module
    climate = get_climate(getattr(args, "climate", None) or theme.climates[0])
    n = args.size
    lo = math.floor(h.min() / 10.0) * 10.0
    hi = math.ceil(h.max() / 10.0) * 10.0
    png = f"{args.out}_heightmap.png"
    write_png16(png, h, lo, hi)
    land = h >= 0
    shares, median = land_stats(h)
    base = theme_params(theme)
    stats = {
        "file": png,
        "size_px": n,
        "map_side_km": (n - 1) * PX_FINE / 1000,
        "seed": args.seed,
        "theme": theme.name,
        "climate": climate.name,
        "import_settings": {"Minimum Height": lo, "Maximum Height": hi, "Water Level": 0},
        "land_fraction": round(float(land.mean()), 3),
        "height_m": {"min": round(float(h.min()), 1), "max": round(float(h.max()), 1),
                     "land_median": median},
        "land_slope_share": dict(zip(("<3%", "<8%", ">40%"), shares)),
        **extra,
        "params": {k: P[k] for k in P if k not in base or P[k] != base[k]},
    }
    with open(f"{args.out}_settings.json", "w") as f:
        json.dump(stats, f, indent=2)
    if climate.maps is not None:
        b, layers = climate.maps(h, ocean, fields, PX_FINE, P)
        climate.write(args.out, b, layers)
        stats["biome_share"] = {str(i): round(float((b == i).mean()), 3) for i in range(len(climate.biomes))}
        with open(f"{args.out}_settings.json", "w") as f:
            json.dump(stats, f, indent=2)
    else:
        log(f"no biome masks for the {climate.title} climate yet")
    step = max(1, n // 2048)
    small = h[::step, ::step]
    Image.fromarray(colorize(small, PX_FINE * step)).save(f"{args.out}_preview.png")
    c0 = n // 2 - 512
    Image.fromarray(colorize(h[c0:c0 + 1024, c0:c0 + 1024], PX_FINE)).save(f"{args.out}_preview_crop.png")
    log("written: " + ", ".join([png, f"{args.out}_preview.png", f"{args.out}_settings.json"]))
    print(json.dumps(stats, indent=2))
    return stats


def generate_ria_coast(args, P, theme):
    """The South China ria coast (theme ria_coast): run the whole pipeline;
    `args` carries seed, size, water, drops, out, debug, climate (and cpu)."""
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n = args.size
    assert (n - 1) % UPSAMPLE == 0, "--size must be 4k+1 (e.g. 2049, 4097)"
    nc = (n - 1) // UPSAMPLE + 1
    dxc = PX_FINE * UPSAMPLE
    rng = np.random.default_rng(args.seed)
    log(f"seed {args.seed}: {n}x{n} px = {(n - 1) * PX_FINE / 1000:.1f} km; coarse grid {nc}x{nc} @ {dxc:.0f} m")
    cpu = getattr(args, "cpu", False)
    xp.prewarm(cpu)         # the coarse stages run on the CPU meanwhile

    # 1. paleo-landscape layout
    ocean_p, U, K, h0, zones = make_layout(nc, rng, dxc, P)
    log(f"layout: paleo sea {ocean_p.mean() * 100:.0f}%")

    # 2. landscape evolution graded to the paleo coast
    s_c = zones["s_c"]
    n2 = min(P["steps_pinned"], P["steps"] - 1)
    hc, _, _, _ = evolve(h0, ocean_p, U, K, zones["kd"], P["G"], s_c, dxc,
                         P["steps"] - n2, P["dt"], P["a_c"], flow_random=P["flow_random"], seed=args.seed)
    if args.debug:
        Image.fromarray(colorize(np.where(ocean_p, -20.0, hc), dxc)).save(f"{args.out}_dbg0_paleo.png")

    # 3. sea-level rise: the lower valleys drown into bays and estuaries
    hc, ocean_c, rise = transgress(hc, ocean_p, args.water, P)
    log(f"sea-level rise {rise:.1f} m: sea {ocean_c.mean() * 100:.0f}%")

    # 4. major rivers on the new coast. The largest build deltas into their
    # drowned valleys; then the drainage is re-routed across the new plains
    # and the rivers picked again, so every mouth sits on the new shore.
    def route_and_select():
        hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), nc, nc, 1e-4)
        rcv, dr, A = flow_routing(hf, ocean_c.ravel(), order, nc, nc, dxc)
        return select_rivers(hc, ocean_c, A, rcv, dxc, P)

    rivers = route_and_select()
    delta_c = np.zeros_like(ocean_c)
    for r in rivers[:P["n_deltas"]]:
        hc, ocean_c, dmask = build_delta(hc, ocean_c, r, rng, dxc, P)
        delta_c |= dmask
        log(f"  delta: {dmask.sum() * dxc ** 2 / 1e6:.1f} km^2")
    if delta_c.any():
        rivers = [finish_river(r, P) if delta_c[r["ys"][0], r["xs"][0]] else r for r in route_and_select()]

    # free meanders need room: across the soft delta alluvium the room is
    # the distance to the delta's edge; elsewhere the floodplain corridor
    if delta_c.any():
        room = ndimage.distance_transform_edt(delta_c) * dxc
        for r in rivers:
            w = np.clip(P["fp_w"] * np.sqrt(r["A"] / 1e6), P["fp_w_min"], P["fp_w_max"])
            r["w_fp"] = np.maximum(w, np.minimum(room[r["ys"], r["xs"]], P["delta_room_max"]))
    for r in rivers:
        log(f"  river: mouth A {r['A'][0] / 1e6:.0f} km^2, main stem {r['s'][-1] / 1000:.1f} km, "
            f"wet reach {r['L_w'] / 1000:.1f} km")

    # 5. more evolution with the new base level, the rivers pinned to graded
    # profiles and the deltas held; the sea floor is held at 0 meanwhile
    pinned, zpin = river_corridors(hc.shape, ocean_c, rivers, dxc, P)
    hc[pinned] = zpin[pinned]
    bathy = hc[ocean_c].copy()
    hc[ocean_c] = 0.0
    U2 = np.where(delta_c, 0.0, U)
    hc, A, rcv, order = evolve(hc, ocean_c, U2, K, zones["kd"], P["G"], s_c, dxc, n2, P["dt"], P["a_c"],
                               pinned=pinned | delta_c, label="after the rise",
                               flow_random=P["flow_random"], seed=args.seed)
    hc[ocean_c] = np.minimum(bathy, -0.5)
    # 5a. relief above the drainage network is raised (hills x relief_k_hill,
    # ranges x relief_k_mtn); valley floors, river corridors, the delta and
    # the plains stay where they are
    hc = raise_relief(hc, order, rcv, A, zones["mtn"], ocean_c | pinned | delta_c, P)
    if args.debug:
        Image.fromarray(colorize(hc, dxc)).save(f"{args.out}_dbg1_evolved.png")

    # 5b. caprock mesas on the red-bed zone
    hc = danxia(hc, zones["plat"], ocean_c, dxc, P, args.seed, zones["trend"])

    # 6. alluvial valley floors, at most fill_relief of the local valley depth
    hc, flat_c = valley_floors(hc, ocean_c, pinned | delta_c, zones["mtn"], P, dxc,
                               dbg=args.out if args.debug else None)

    # keep narrow rias open at 4 m: no corner-only links in the sea, and sea
    # cells at least ria_min_depth deep, so interpolation cannot close them
    ocean_c = open_diagonals(ocean_c)
    hc = np.where(ocean_c, np.minimum(hc, -P["ria_min_depth"]), hc)

    # 7. upsample + detail; the coastline is the 0 m contour of the terrain.
    # The 4 m array work from here on runs on the GPU if there is one.
    log(f"backend: {xp.init(cpu)}")
    w_det = white_noise(n, rng)
    w_rid = white_noise(n, rng)
    # D8 leaves dead-straight trunk valleys in the uplifted range: bend them
    # with a smooth displacement inside the range, away from the rivers
    # (own random stream)
    disp = None
    if P["mtn_warp"] > 0 and zones["mtn"].max() > 0.35:
        wrng = np.random.default_rng([int(args.seed), 0xA4])
        d_corr = ndimage.distance_transform_edt(~(pinned | delta_c | ocean_c)) * dxc
        wgt = smoothstep(0.35, 0.7, zones["mtn"]) * smoothstep(300.0, 900.0, d_corr) * P["mtn_warp"] / dxc
        disp = np.stack([spectral_noise(nc, wrng, beta=3.0, lmax=1600 / dxc, lmin=500 / dxc) * wgt
                         for _ in range(2)])
    h, fpw, Kf, plat_f, mtn_f, slope_s = upsample(n, hc, flat_c, K, zones["plat"], zones["mtn"],
                                                  w_det, w_rid, P["k_fine"] / P["k"], disp)
    del w_det, w_rid
    h, ocean = sea_from_contour(h, px=PX_FINE)
    log(f"upsampled + detail; sea {ocean.mean() * 100:.0f}%")
    # rounded crests (off while crest_round_k = 0); Danxia cliffs stay sharp
    h = round_crests(h, ocean, P, keep=plat_f > 0.3)
    if args.debug:
        dbg_crop(h, ocean, f"{args.out}_dbg2_detail")

    # 8. fine fluvial incision at 4 m (gullies), floors and corridors spared
    h = fine_incision(h, ocean, fpw, Kf, slope_s, plat_f, P, args)
    del Kf, slope_s

    # 8b. tower karst (Guilin / Li River) on the karst plain, clear of the
    # river corridors
    # karst islands (Ha Long Bay): the sea off the karst province's stretch
    # of coast, away from the shore
    d_off = ndimage.distance_transform_edt(ocean_c) * dxc
    isl_c = (ocean_c & (np.abs(zones["along"] - zones["karst_along"]) < P["karst_rl"])
             & (d_off > 150.0) & (d_off < P["karst_isl_reach"])).astype(np.float32)
    karst_f, corridor_f, isl_f = resample(n, [(zones["karst"], 1), (pinned.astype(np.float32), 0),
                                              (ndimage.gaussian_filter(isl_c, 3.0), 1)])
    karst_f = np.clip(karst_f, 0.0, 1.0)
    corridor_f = corridor_f > 0.5
    isl_f = np.clip(isl_f, 0.0, 1.0)
    if karst_f.max() > 0.5:
        h = tower_karst(h, karst_f, ocean, corridor_f, PX_FINE, rng, P)
        log(f"tower karst: {(karst_f > 0.5).mean() * 100:.0f}% of the map")
    if args.debug:
        dbg_crop(h, ocean, f"{args.out}_dbg4_karst")

    # 9. water
    h, harbours = seabed(h, ocean, rivers, PX_FINE, P)
    log(f"sea floor: {len(harbours)} natural deep-water harbour(s)")
    if isl_f.max() > 0.5:
        h = karst_islands(h, isl_f, ocean, PX_FINE, rng, P)
        ocean &= h < 0
        log("karst islands")
    h = land_floor(h, ocean)
    h, n_wet = carve_rivers(h, ocean, rivers, rng, P)
    h = finish_water(h, ocean)
    # slope cap; karst towers and islands keep steeper walls
    h = slope_cap(h, ocean, ndimage.binary_dilation((karst_f > 0.2) | (isl_f > 0.2), iterations=8), P)
    n_wet = int(((h < 0) & ~ocean).sum())
    log(f"water: rivers {n_wet * PX_FINE ** 2 / 1e6:.2f} km^2 of open water inland")

    # 10. export
    half = (n - 1) * PX_FINE / 2
    return export(args, P, theme, h, ocean, {"mtn": mtn_f, "plat": np.maximum(plat_f, karst_f)}, {
        "river_water_km2": round(n_wet * PX_FINE ** 2 / 1e6, 2),
        "deep_harbours_xy_m": [[round(x * PX_FINE - half), round(half - y * PX_FINE)] for x, y in harbours],
        "rivers": [{"mouth_area_km2": round(float(r["A"][0]) / 1e6, 1),
                    "wet_reach_km": round(r["L_w"] / 1000, 1)} for r in rivers],
    })
