"""South China ria coast pipeline (theme ``ria_coast``).

Runs: paleo layout -> evolution -> sea-level rise -> deltas & rivers ->
pinned evolution -> relief exaggeration -> Danxia mesas -> valley floors ->
4 m upsample & detail -> fine incision -> tower karst -> seabed & karst
islands -> river carving -> slope cap -> export.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from . import xp
from .coast import build_delta, open_diagonals, sea_from_contour, seabed, transgress
from .common import PX_FINE, log
from .evolve import evolve
from .kernels import flow_routing, priority_flood
from .landforms import danxia, karst_islands, tower_karst
from .layout import make_layout
from .noise import smoothstep, spectral_noise, white_noise
from .render import colorize, dbg_crop
from .rivers import carve_rivers, finish_river, floodplain_half_width, river_corridors, select_rivers
from .stages import (
    export,
    fine_incision,
    finish_water,
    init_run,
    land_floor,
    raise_relief,
    resample,
    round_crests,
    slope_cap,
    upsample,
    valley_floors,
)
from .themes.base import Theme


def generate_ria_coast(args: Any, P: Mapping[str, Any], theme: Theme) -> dict[str, Any]:
    """Run the South China ria coast generation pipeline."""
    n, nc, dxc, rng, cpu = init_run(args)

    # 1. paleo-landscape layout
    ocean_p, U, K, h0, zones = make_layout(nc, rng, dxc, P)
    log(f"layout: paleo sea {ocean_p.mean() * 100:.0f}%")

    # 2. landscape evolution graded to the paleo coast
    s_c = zones["s_c"]
    n2 = 0 if P["steps"] <= 0 else min(max(0, P["steps_pinned"]), P["steps"] - 1)
    hc, _, _, _ = evolve(
        h0,
        ocean_p,
        U,
        K,
        zones["kd"],
        P["G"],
        s_c,
        dxc,
        P["steps"] - n2,
        P["dt"],
        P["a_c"],
        flow_random=P["flow_random"],
        seed=args.seed,
    )
    if args.debug:
        Image.fromarray(colorize(np.where(ocean_p, -20.0, hc), dxc)).save(f"{args.out}_dbg0_paleo.png")

    # 3. sea-level rise: lower valleys drown into bays and estuaries
    hc, ocean_c, rise = transgress(hc, ocean_p, args.water, P)
    log(f"sea-level rise {rise:.1f} m: sea {ocean_c.mean() * 100:.0f}%")

    # 4. major rivers and deltas on the new coast
    def route_and_select() -> list[dict[str, Any]]:
        hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), nc, nc, 1e-4)
        rcv, _, A = flow_routing(hf, ocean_c.ravel(), order, nc, nc, dxc)
        return select_rivers(hc, ocean_c, A, rcv, dxc, P)

    rivers = route_and_select()
    delta_c = np.zeros_like(ocean_c)
    for r in rivers[:P["n_deltas"]]:
        hc, ocean_c, dmask = build_delta(hc, ocean_c, r, rng, dxc, P)
        delta_c |= dmask
        log(f"  delta: {dmask.sum() * dxc ** 2 / 1e6:.1f} km^2")
    if delta_c.any():
        rivers = [finish_river(r, P) if delta_c[r["ys"][0], r["xs"][0]] else r for r in route_and_select()]
        room = ndimage.distance_transform_edt(delta_c) * dxc
        for r in rivers:
            w = floodplain_half_width(r["A"], P)
            r["w_fp"] = np.maximum(w, np.minimum(room[r["ys"], r["xs"]], P["delta_room_max"]))
    for r in rivers:
        log(f"  river: mouth A {r['A'][0] / 1e6:.0f} km^2, main stem {r['s'][-1] / 1000:.1f} km, "
            f"wet reach {r['L_w'] / 1000:.1f} km")

    # 5. post-rise evolution with pinned river corridors and held deltas
    pinned, zpin = river_corridors(hc.shape, ocean_c, rivers, dxc, P)
    hc[pinned] = zpin[pinned]
    bathy = hc[ocean_c].copy()
    hc[ocean_c] = 0.0
    U2 = np.where(delta_c, 0.0, U)
    hc, A, rcv, order = evolve(
        hc,
        ocean_c,
        U2,
        K,
        zones["kd"],
        P["G"],
        s_c,
        dxc,
        n2,
        P["dt"],
        P["a_c"],
        pinned=pinned | delta_c,
        label="after the rise",
        flow_random=P["flow_random"],
        seed=args.seed,
    )
    hc[ocean_c] = np.minimum(bathy, -0.5)

    # 5a. relief exaggeration above drainage; 5b. Danxia mesas
    hc = raise_relief(hc, order, rcv, A, zones["mtn"], ocean_c | pinned | delta_c, P)
    if args.debug:
        Image.fromarray(colorize(hc, dxc)).save(f"{args.out}_dbg1_evolved.png")
    hc = danxia(hc, zones["plat"], ocean_c, dxc, P, args.seed, zones["trend"])

    # 6. alluvial valley floors and narrow-ria protection
    hc, flat_c = valley_floors(hc, ocean_c, pinned | delta_c, zones["mtn"], P, dxc, dbg=args.out if args.debug else None)
    ocean_c = open_diagonals(ocean_c)
    hc = np.where(ocean_c, np.minimum(hc, -P["ria_min_depth"]), hc)

    # 7. upsample + detail; 4 m array work runs on GPU if available
    log(f"backend: {xp.init(cpu)}")
    w_det = white_noise(n, rng)
    w_rid = white_noise(n, rng)
    disp = None
    if P["mtn_warp"] > 0 and zones["mtn"].max() > 0.35:
        wrng = np.random.default_rng([int(args.seed), 0xA4])
        d_corr = ndimage.distance_transform_edt(~(pinned | delta_c | ocean_c)) * dxc
        wgt = smoothstep(0.35, 0.7, zones["mtn"]) * smoothstep(300.0, 900.0, d_corr) * P["mtn_warp"] / dxc
        disp = np.stack([spectral_noise(nc, wrng, beta=3.0, lmax=1600 / dxc, lmin=500 / dxc) * wgt for _ in range(2)])
    h, fpw, Kf, plat_f, mtn_f, slope_s = upsample(
        n, hc, flat_c, K, zones["plat"], zones["mtn"], w_det, w_rid, P["k_fine"] / P["k"], disp
    )
    del w_det, w_rid
    h, ocean = sea_from_contour(h, px=PX_FINE)
    log(f"upsampled + detail; sea {ocean.mean() * 100:.0f}%")
    h = round_crests(h, ocean, P, keep=plat_f > 0.3)
    if args.debug:
        dbg_crop(h, ocean, f"{args.out}_dbg2_detail")

    # 8. fine fluvial incision and tower karst
    h = fine_incision(h, ocean, fpw, Kf, slope_s, plat_f, P, args)
    del Kf, slope_s

    d_off = ndimage.distance_transform_edt(ocean_c) * dxc
    isl_c = (
        ocean_c
        & (np.abs(zones["along"] - zones["karst_along"]) < P["karst_rl"])
        & (d_off > 150.0)
        & (d_off < P["karst_isl_reach"])
    ).astype(np.float32)
    karst_f, corridor_f, isl_f = resample(
        n, [(zones["karst"], 1), (pinned.astype(np.float32), 0), (ndimage.gaussian_filter(isl_c, 3.0), 1)]
    )
    karst_f = np.clip(karst_f, 0.0, 1.0)
    corridor_f = corridor_f > 0.5
    isl_f = np.clip(isl_f, 0.0, 1.0)
    if karst_f.max() > 0.5:
        h = tower_karst(h, karst_f, ocean, corridor_f, PX_FINE, rng, P)
        log(f"tower karst: {(karst_f > 0.5).mean() * 100:.0f}% of the map")
    if args.debug:
        dbg_crop(h, ocean, f"{args.out}_dbg4_karst")

    # 9. seabed, karst islands, rivers, water finishing, slope cap
    h, harbours = seabed(h, ocean, rivers, PX_FINE, P)
    log(f"sea floor: {len(harbours)} natural deep-water harbour(s)")
    if isl_f.max() > 0.5:
        h = karst_islands(h, isl_f, ocean, PX_FINE, rng, P)
        ocean &= h < 0
        log("karst islands")
    h = land_floor(h, ocean)
    h = carve_rivers(h, ocean, rivers, rng, P)
    h = finish_water(h, ocean)
    h = slope_cap(h, ocean, ndimage.binary_dilation((karst_f > 0.2) | (isl_f > 0.2), iterations=8), P)
    n_wet = int(((h < 0) & ~ocean).sum())
    log(f"water: rivers {n_wet * PX_FINE ** 2 / 1e6:.2f} km^2 of open water inland")

    # 10. export
    half = (n - 1) * PX_FINE / 2
    return export(
        args,
        P,
        theme,
        h,
        ocean,
        {"mtn": mtn_f, "plat": np.maximum(plat_f, karst_f)},
        {
            "river_water_km2": round(n_wet * PX_FINE ** 2 / 1e6, 2),
            "deep_harbours_xy_m": [[round(x * PX_FINE - half), round(half - y * PX_FINE)] for x, y in harbours],
            "rivers": [
                {"mouth_area_km2": round(float(r["A"][0]) / 1e6, 1), "wet_reach_km": round(r["L_w"] / 1000, 1)}
                for r in rivers
            ],
        },
    )
