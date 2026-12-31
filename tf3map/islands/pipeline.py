"""End-to-end terrain generation pipeline for the ``islands`` theme."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from .. import xp
from ..coast import open_diagonals, sea_from_contour
from ..common import PX_FINE, UPSAMPLE, log
from ..evolve import evolve
from ..grid_utils import largest_component
from ..kernels import flow_routing, priority_flood
from ..landforms import karst_islands
from ..noise import smoothstep, spectral_noise, white_noise
from ..render import colorize
from ..stages import (
    export,
    fine_incision,
    finish_water,
    init_run,
    land_floor,
    resample,
    round_crests,
    slope_cap,
    upsample,
    valley_floors,
)
from ._common import RIDGE_LEVELS, _coarse_noise, _edge_dist, _main_water, _rng
from .features import coral_cays, hong_island, islet_pads, karst_bay, keep_channels, tombolos
from .layout import make_island_layout
from .plains import (
    _raise_relief_zoned,
    alluvial_fill,
    crenulate_coast,
    inlet_infill,
    plain_texture,
    transgress_islands,
)
from .plateau import dolines, plateau_table
from .report import _downsampled_8m, crest_crossing, pad_report, plateau_report, ridge_report, round_report
from .ridge import ensure_ridge, ensure_route_round
from .seabed import (
    _sink_specks,
    _tilt_hollows,
    beach_faces,
    fill_land_pits,
    fill_sea_pits,
    harbours,
    islets_mask,
    reef_seabed,
    soften_steep,
)
from .volcano import build_volcano, place_volcano, volcano_craters, volcano_disc


def _transgress_and_infill(
    hp: np.ndarray,
    ocean_p: np.ndarray,
    zones: Mapping[str, Any],
    v: Mapping[str, Any] | None,
    dxc: float,
    seed: int,
    water: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Iterate sea-level rise and Holocene inlet infill until the water share matches *water*."""
    extra = np.zeros(ocean_p.shape, bool)
    if v:
        extra |= volcano_disc(ocean_p.shape, v, dxc)
    target = water
    hc = hp
    ocean_c = ocean_p
    held = np.zeros(ocean_p.shape, bool)
    rise = 0.0
    share = 0.0
    for _ in range(4):
        h2, oc2, rise = transgress_islands(hp, ocean_p, target, extra, P)
        hc, ocean_c, held = inlet_infill(h2, oc2, oc2 & ~ocean_p, zones["plain"], dxc, seed, P)
        share = float((ocean_c & ~extra).mean())
        if abs(share - water) < 0.004 or (rise <= P["slr_min"] + 1e-6 and share > water):
            break
        target += water - share
    infill_km2 = float(held.sum()) * dxc ** 2 / 1e6
    log(f"sea-level rise {rise:.1f} m; infill {infill_km2:.1f} km^2; sea {share * 100:.0f}%")
    return hc, ocean_c, held, rise, infill_km2


def _compute_reef_gaps(
    hc: np.ndarray,
    ocean_c: np.ndarray,
    dxc: float,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Coarse weight (0..1) of fringing-reef gaps in front of coarse drainage outlets."""
    nc = hc.shape[0]
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), nc, nc, 1e-4)
    rcv, _, A = flow_routing(hf, ocean_c.ravel(), order, nc, nc, dxc)
    lnd = np.flatnonzero(~ocean_c.ravel())
    to_sea = ocean_c.ravel()[rcv[lnd]]
    out_a = np.zeros(nc * nc)
    np.add.at(out_a, rcv[lnd][to_sea], A[lnd][to_sea])
    sg = P["reef_gap_w"] / dxc
    q = ndimage.gaussian_filter(out_a.reshape(nc, nc) / P["reef_gap_a"], sg) * 2 * math.pi * sg ** 2
    return smoothstep(0.25, 0.9, q)


def _build_warp_field(
    nc: int,
    dxc: float,
    flat_c: np.ndarray,
    zones: Mapping[str, Any],
    seed: int,
    P: Mapping[str, Any],
) -> np.ndarray | None:
    """Smooth coarse displacement field bending threshold-slope hill crests while keeping plains fixed."""
    if P["isl_warp"] <= 0:
        return None
    wrng = _rng(seed, 0xA4)
    flat_d = ndimage.maximum_filter(np.clip(flat_c, 0.0, 1.0), size=int(2 * 150.0 / dxc) + 1)
    yc_, xc_ = np.mgrid[0:nc, 0:nc] * dxc
    e_c = _edge_dist(xc_, yc_, (nc - 1) * dxc)
    del yc_, xc_
    wgt = (
        smoothstep(0.15, 0.5, zones["hill"] + zones["spine"])
        * (1.0 - flat_d)
        * P["isl_warp"]
        / dxc
        * smoothstep(P["isl_edge_keep"] + 100.0, P["isl_edge_keep"] + 700.0, e_c)
    )
    wgt = ndimage.gaussian_filter(wgt, 4.0)
    disp = np.stack([spectral_noise(nc, wrng, beta=3.0, lmax=1600 / dxc, lmin=400 / dxc) * wgt for _ in range(2)])
    if P["isl_warp_fine"] > 0:
        frng = _rng(seed, 0xA5)
        wf = wgt * (P["isl_warp_fine"] / P["isl_warp"])
        disp = disp + np.stack(
            [spectral_noise(nc, frng, beta=2.6, lmax=600 / dxc, lmin=160 / dxc) * wf for _ in range(2)]
        )
    return disp


def _place_sea_karst(
    h: np.ndarray,
    ocean: np.ndarray,
    vfoot: np.ndarray,
    sites: list[tuple[int, int]],
    shel: np.ndarray,
    pads: list[dict[str, Any]],
    seed: int,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float] | None]:
    """Place Phang Nga-style sea karst islets and optional Koh Hong lagoon island in the most sheltered bay."""
    n = h.shape[0]
    isl_f = np.zeros((n, n), np.float32)
    hong = np.zeros((n, n), bool)
    karst_xy: tuple[float, float] | None = None
    room_h = 0.0
    if not P["isl_karst"]:
        return h, ocean, isl_f, hong, karst_xy
    zk, karst_xy = karst_bay(ocean, vfoot, sites, shel, PX_FINE, P)
    if zk is None or zk.max() <= 0.5:
        return h, ocean, isl_f, hong, karst_xy
    isl_f = zk
    if P["isl_hong"]:
        dz = ndimage.distance_transform_edt(ocean[::4, ::4]) * PX_FINE * 4
        need = 2.0 * P["isl_hong_r_min"] + P["isl_hong_site"] + P["isl_hong_channel"]
        pc4 = PX_FINE * 4
        yy4, xx4 = np.mgrid[0:dz.shape[0], 0:dz.shape[1]] * pc4
        side4 = (n - 1) * PX_FINE
        dz = np.minimum(dz, _edge_dist(xx4, yy4, side4) - P["isl_edge_keep"])
        del yy4, xx4
        sc = np.where(zk[::4, ::4] > 0.6, dz, 0.0)
        if float(sc.max()) - 150.0 < need:
            wide = ndimage.binary_dilation(zk[::4, ::4] > 0.3, iterations=int(1500.0 / (PX_FINE * 4)))
            sc = np.where(wide, dz, 0.0)
        room = room_h = float(sc.max()) - 150.0
        if _rng(seed, 0x4087).random() >= P["isl_hong_p"]:
            room = room_h = -1.0
        if room > need:
            j = int(np.argmax(sc))
            ky, kx = divmod(j, sc.shape[1])
            h, hong = hong_island(h, ocean, kx * 4 * PX_FINE, ky * 4 * PX_FINE, _rng(seed, 0x4086), P, room)
            isl_f = np.where(ndimage.binary_dilation(hong, iterations=25), 0.0, isl_f).astype(np.float32)
            ocean = _main_water(h < 0)
            ter = hong[::4, ::4] & (h[::4, ::4] > 0.5) & (h[::4, ::4] < 8.0)
            if ter.any():
                dt_ = ndimage.distance_transform_edt(ter)
                ty, tx = np.unravel_index(int(np.argmax(dt_)), dt_.shape)
                pads.append(
                    dict(
                        y=int(ty * 4),
                        x=int(tx * 4),
                        r=float(dt_.max()) * 16.0,
                        z=float(h[ty * 4, tx * 4]),
                        km2=float(hong.sum()) * PX_FINE ** 2 / 1e6,
                        built=False,
                    )
                )
    h = karst_islands(h, isl_f, ocean, PX_FINE, _rng(seed, 0x4A57), P)
    ocean &= h < 0
    assert karst_xy is not None
    log(
        f"sea karst round ({karst_xy[0] / 1000:.1f}, {karst_xy[1] / 1000:.1f}) km"
        + (", with a lagoon island" if hong.any() else f", no room for a lagoon island ({room_h:.0f} m)")
    )
    return h, ocean, isl_f, hong, karst_xy


def _finish_and_clean(
    h: np.ndarray,
    ocean: np.ndarray,
    isl_f: np.ndarray,
    hong: np.ndarray,
    vfoot: np.ndarray,
    plat_f: np.ndarray,
    pit_keep: np.ndarray,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Land floor, isolated water finish, steep softening, slope cap, speck removal,
    land pit fill, 4-connected sea cleanup, and edge clearance check."""
    h = land_floor(h, ocean)
    h = finish_water(h, ocean)
    steep_k = ndimage.binary_dilation((isl_f > 0.2) | hong, iterations=8)
    h = soften_steep(h, ocean, steep_k | ndimage.binary_dilation(vfoot, iterations=10) | (plat_f > 0.3), P)
    h_cap = h.copy()
    h = slope_cap(h, ocean, steep_k, P)
    capped = ndimage.binary_dilation((h_cap - h) > 1.0, iterations=3) & ~ocean & ~steep_k
    del h_cap
    if capped.any():
        h = np.where(capped, np.minimum(h, ndimage.gaussian_filter(h, 1.5)), h)
    ocean = _main_water(h < 0)
    h = np.where((h < 0) & ~ocean, 0.3, h)
    _, nw = ndimage.label(h < 0, structure=np.ones((3, 3)))

    h, ocean = _sink_specks(h, ocean)
    h = fill_land_pits(h, ocean, pit_keep, P)
    # Remove diagonal-only water corners so the sea is strictly 4-connected.
    wet4 = h < 0
    main4 = largest_component(wet4, conn8=False)
    detached = wet4 & ~main4
    if detached.any():
        h = np.where(detached, 0.3, h)
        ocean = main4
    h = np.where(h < 0, np.minimum(h, -0.1), np.maximum(h, 0.1))
    ke = int(P["isl_edge_keep"] / PX_FINE)
    eb = np.zeros(h.shape, bool)
    eb[:ke, :] = eb[-ke:, :] = eb[:, :ke] = eb[:, -ke:] = True
    edge_land = float((eb & (h >= 0)).sum()) * PX_FINE ** 2 / 1e6
    if edge_land > 0:
        log(f"WARNING: {edge_land:.3f} km^2 of land within {P['isl_edge_keep']:.0f} m of the map edges")
    del eb
    return h, ocean, int(nw), edge_land


def generate(args: Any, P: dict[str, Any], theme: Any) -> dict[str, Any]:
    """Run the South-East Asian tropical islands terrain pipeline."""
    n, nc, dxc, rng, cpu = init_run(args)
    seed = int(args.seed)

    # 1. Layout and 2. evolution graded to the paleo coast.
    ocean_p, U, K, h0, zones = make_island_layout(nc, rng, dxc, P, args.water)
    v, pl = zones["volcano"], zones["plateau"]
    rd = zones["ridge"]
    log(
        f"layout: paleo land {(~ocean_p).mean() * 100:.0f}%, {len(zones['sats'])} other islands"
        + (f", plateau island r {pl['R'] / 1000:.1f} km" if pl else "")
        + (
            f"; volcano {'joined' if v['joined'] else 'separate'}, rim {v['H']:.0f} m, "
            f"coast radius {v['r_c'] / 1000:.1f} km"
            if v
            else "; no volcano"
        )
        + f"; ridge ends {'open' if rd['ends'][0] else 'closed'}/{'open' if rd['ends'][1] else 'closed'}, "
        f"way round level {rd['level']} ({RIDGE_LEVELS[rd['level']]}), no designed passes"
    )
    s_c = zones["s_c"]
    n2 = 0 if P["steps"] <= 0 else min(max(0, P["steps_pinned"]), P["steps"] - 1)
    hp, _, _, _ = evolve(
        h0, ocean_p, U, K, zones["kd"], P["G"], s_c, dxc, P["steps"] - n2, P["dt"], P["a_c"],
        flow_random=P["flow_random"], seed=seed,
    )
    if args.debug:
        Image.fromarray(colorize(np.where(ocean_p, -20.0, hp), dxc)).save(f"{args.out}_dbg0_paleo.png")

    # 3. Sea-level rise and Holocene infill, iterated to the target water share.
    hc, ocean_c, held, rise, infill_km2 = _transgress_and_infill(hp, ocean_p, zones, v, dxc, seed, args.water, P)
    if v:
        v, hc, ocean_c = place_volcano(v, hc, ocean_c, dxc, P)
        log(f"volcano at ({v['cx'] / 1000:.1f}, {v['cy'] / 1000:.1f}) km, gap to the island {v['gap']:.0f} m")

    # 4. Evolution after the rise (infill held), relief raise, ridge check, plateau & plains.
    bathy = hc[ocean_c].copy()
    hc[ocean_c] = 0.0
    hc, A, rcv, order = evolve(
        hc, ocean_c, np.where(held, 0.0, U), K, zones["kd"], P["G"], s_c, dxc, n2, P["dt"], P["a_c"],
        pinned=held, label="after the rise", flow_random=P["flow_random"], seed=seed,
    )
    hc[ocean_c] = np.minimum(bathy, -0.5)
    hc = _raise_relief_zoned(hc, order, rcv, A, zones, ocean_c | held, P)
    sat = zones["sat_land"] & ~zones["main_land"] & ~ocean_c
    hc = np.where(sat, hc * P["sat_relief"], hc)
    hc, lift, lower = ensure_ridge(hc, ocean_c, zones, P, dxc)
    log(
        f"ridge relief scaled x{lift:.2f} where the crest was low, x{lower:.2f} where high "
        f"(cap {rd['crest_max']:.0f} m)"
    )
    hc, ocean_c, plat_info = plateau_table(hc, ocean_c, zones, dxc, P, seed)
    hc0 = hc
    hc, w_bp = alluvial_fill(hc0, ocean_c, zones, dxc, P, seed)
    n_boost = 0
    if rd["round"]:
        hc, w_bp, n_boost, ocean_c = ensure_route_round(hc, w_bp, ocean_c, zones, dxc, P, seed)
    if plat_info:
        pmk = plat_info["land"] & ~ocean_c
        hc = np.where(pmk, hc0, hc)
        w_bp = np.where(pmk, 0.0, w_bp)
    hc, ocean_c = crenulate_coast(hc, ocean_c, w_bp, zones, dxc, P, seed)
    log(
        f"alluvial plains: {(w_bp > 0.9).sum() * dxc ** 2 / 1e6:.1f} km^2"
        + (f" ({n_boost} strand plain(s) built out to join the lowland round the ridge)" if n_boost else "")
    )
    if args.debug:
        Image.fromarray(colorize(hc, dxc)).save(f"{args.out}_dbg1_evolved.png")
    hc, flat_c = valley_floors(
        hc, ocean_c, held | (w_bp > 0.9), zones["mtn"], P, dxc, dbg=args.out if args.debug else None
    )
    flat_c = np.maximum(flat_c, w_bp)
    if plat_info:
        flat_c = np.maximum(flat_c, 0.8 * plat_info["spur"])
    ocean_c = open_diagonals(ocean_c)
    hc = np.where(ocean_c, np.minimum(hc, -P["ria_min_depth"]), hc)
    gap_c = _compute_reef_gaps(hc, ocean_c, dxc, P)

    # 5. Upsample to 4 m, optionally add volcano, derive sea mask, and texture plains.
    log(f"backend: {xp.init(cpu)}")
    w_det = white_noise(n, rng)
    w_rid = white_noise(n, rng)
    disp = _build_warp_field(nc, dxc, flat_c, zones, seed, P)
    h, fpw, Kf, plat_f, mtn_f, slope_s = upsample(
        n, hc, flat_c, K, zones["plat"], zones["mtn"], w_det, w_rid, P["k_fine"] / P["k"], disp
    )
    del disp
    tab_f = resample(n, [(plat_info["table"], 1)])[0] if plat_info else None
    (near_s,) = resample(n, [(np.where(zones["main_land"], smoothstep(0.03, 0.35, zones["spine"]), 1.0), 1)])
    Kf = Kf * (P["foot_k_fine"] + (1.0 - P["foot_k_fine"]) * near_s)
    del near_s, w_det, w_rid
    vfoot = np.zeros((n, n), bool)
    vinfo: dict[str, Any] | None = None
    if v:
        kland = float(np.median(Kf[h > 0]))
        h, vfoot, vinfo = build_volcano(h, v, PX_FINE, P)
        fpw[vfoot] = smoothstep(25.0, 8.0, h[vfoot])
        Kf[vfoot] = P["volc_k_fine"] * kland
        gy, gx = np.gradient(h, PX_FINE)
        slope_s = ndimage.gaussian_filter(np.hypot(gx, gy), 6)
        del gy, gx
    h, ocean = sea_from_contour(h, px=PX_FINE)
    h = plain_texture(h, ocean, fpw, nc, seed, P)
    log(
        f"upsampled{', volcano built (%d cinder cones)' % len(vinfo['cones']) if vinfo else ''}; "
        f"sea {ocean.mean() * 100:.0f}%"
    )

    # 6. Crest rounding, 4 m fine incision, craters, and plateau dolines.
    h = round_crests(h, ocean, P, keep=(plat_f > 0.3) | vfoot)
    h_pre = h.copy()
    h = fine_incision(h, ocean, fpw, Kf, slope_s, plat_f, P, args)
    h = _tilt_hollows(h, h_pre, ocean, P)
    del h_pre, Kf, slope_s, fpw
    pit_keep = np.zeros(h.shape, bool)
    if v and vinfo is not None:
        h, pit_keep = volcano_craters(h, v, vinfo, PX_FINE, P)
    if tab_f is not None:
        h, dkeep = dolines(h, ocean, tab_f, PX_FINE, _rng(seed, 0xD01), P)
        pit_keep = pit_keep | dkeep

    # 7. Tombolos, channel clearance, islet sites, harbours, reef seabed, and beaches.
    avoid = ndimage.binary_dilation(vfoot, iterations=100) if v else None
    h, ocean, n_tomb, necks = tombolos(h, ocean, avoid, PX_FINE, P, seed)
    h, ocean = keep_channels(h, ocean, PX_FINE, P)
    excl = ndimage.binary_dilation(vfoot, iterations=25) if v else np.zeros(h.shape, bool)
    if tab_f is not None:
        excl |= tab_f > 0.5
    h, pads = islet_pads(h, ocean, excl, PX_FINE, P, seed)
    ocean = ocean & (h < 0)
    if plat_info:
        sy4, sx4 = plat_info["site"][0] * UPSAMPLE, plat_info["site"][1] * UPSAMPLE
        lab_p, _ = ndimage.label(~ocean[::4, ::4], structure=np.ones((3, 3)))
        kp = lab_p[sy4 // 4, sx4 // 4]
        km2 = float((lab_p == kp).sum()) * (PX_FINE * 4) ** 2 / 1e6 if kp else 0.0
        pads.append(dict(y=sy4, x=sx4, r=150.0, z=float(h[sy4, sx4]), km2=km2, built=False))
    log(
        f"island sites: {sum(p['built'] for p in pads)} terraces built, "
        f"{sum(not p['built'] for p in pads)} islands flat enough already"
    )
    harb, sites, shel = harbours(h, ocean, v, vfoot, PX_FINE, P)
    nrng = _rng(seed, 0x5EA)
    noise_c = [
        _coarse_noise(nc, nrng, 3000.0, 400.0),
        _coarse_noise(nc, nrng, 3000.0, 400.0),
        _coarse_noise(nc, nrng, 3000.0, 400.0),
        _coarse_noise(nc, nrng, 6000.0, 1500.0),      # deep-water depth: broad swells
        _coarse_noise(nc, nrng, 3000.0, 400.0),
    ]
    gap_f, shel_f, nW, nF, nD, nB, nP = resample(n, [(gap_c, 1), (shel[:nc, :nc], 1)] + [(f, 1) for f in noise_c])
    h, reef_w = reef_seabed(h, ocean, np.clip(gap_f, 0, 1), harb, shel_f, nW, nF, nD, nB, nP, PX_FINE, P)
    h = fill_sea_pits(h, ocean)
    del gap_f, shel_f, nW, nF, nD, nB, nP, harb
    shore = ocean & ndimage.binary_dilation(~ocean, iterations=2)
    log(
        f"tombolos: {n_tomb}; reefs along {(reef_w[shore] > 0.5).mean() * 100:.0f}% of the shore; "
        f"{len(sites)} natural deep-water harbour(s)"
    )
    h = beach_faces(h, ocean, P)

    # 8. Sea karst with optional lagoon island and coral cays.
    h, ocean, isl_f, hong, karst_xy = _place_sea_karst(h, ocean, vfoot, sites, shel, pads, seed, P)
    cays: list[tuple[float, float]] = []
    if P["isl_cays"] > 0:
        h, cays = coral_cays(h, ocean, _rng(seed, 0xCA7), P)
        ocean &= h < 0
        log(f"coral cays: {len(cays)}")
    h = fill_sea_pits(h, ocean, keep=hong if hong.any() else None)

    # 9. Land floor, isolated water, steep softening, slope cap, and pit cleanup.
    h, ocean, nw, edge_land = _finish_and_clean(h, ocean, isl_f, hong, vfoot, plat_f, pit_keep, P)

    # 10. Report and export.
    rep = ridge_report(h, ocean, zones, P)
    grid8 = _downsampled_8m(h)
    rep.update(round_report(h, ocean, zones, dxc, grid8=grid8))
    rep.update(crest_crossing(h, ocean, zones, dxc, grid8=grid8))
    rep["way_round_level"] = int(rd["level"])
    log(
        f"way round level {rd['level']} ({RIDGE_LEVELS[rd['level']]}): "
        f"over the crest at {rep.get('crossing_pct')} % (lowest saddle {rep.get('lowest_saddle_m')} m); "
        f"round it (crest zone blocked) {rep.get('round_grade_pct')} %, "
        f"lowland parts at 8 %: {rep.get('round_parts_8pct')}"
    )
    pad_stats = pad_report(h, ocean, pads, PX_FINE)
    plat_stats = plateau_report(h, ocean, plat_info, PX_FINE)
    if plat_stats:
        log(f"plateau island: {plat_stats}")
    log(
        "island sites: "
        + "; ".join(
            f"{q['island_km2']} km^2: {q['slope150_pct']} % within 150 m, {q['water_m']} m from the water"
            for q in pad_stats
        )
    )
    mrng = _rng(seed, 0x317)
    (mn,) = resample(n, [(_coarse_noise(nc, mrng, 2500.0, 300.0), 1)])
    mtn_f = smoothstep(
        P["mtn_biome_h"] - 60.0,
        P["mtn_biome_h"] + 60.0,
        ndimage.gaussian_filter(h, 6.0) + 50.0 * mn,
    ).astype(np.float32)
    log(
        f"ridge: crest {rep.get('crest_length_km')} of {rep.get('island_length_km')} km, lowest saddle "
        f"{rep.get('lowest_saddle_m')} m; flat {rep.get('flat_lt3pct_side')}; "
        f"other islands {rep.get('other_islands')}"
    )
    half = (n - 1) * PX_FINE / 2
    vland = vfoot & (h >= 0)
    isl = islets_mask(h, ocean, ndimage.binary_dilation(vland, iterations=2), P["islet_max_h"])
    vol_stats = None
    if v and vinfo is not None:
        vol_stats = {
            "type": "joined" if v["joined"] else "separate",
            "rim_m": round(v["H"]),
            "summit_m": round(float(h[vland].max())) if vland.any() else None,
            "centre_xy_m": [round(v["cx"] - half), round(half - v["cy"])],
            "gap_m": round(v["gap"]),
            "cinder_cones": len(vinfo["cones"]),
            "lava_flows": len(vinfo["flows"]),
            "land_km2": round(float(vland.sum()) * PX_FINE ** 2 / 1e6, 1),
        }
    return export(
        args,
        P,
        theme,
        h,
        ocean,
        {
            "mtn": mtn_f,
            "plat": np.maximum(np.maximum(plat_f, isl_f), hong),
            "volcano": vland,
            "islands": isl,
        },
        {
            "sea_level_rise_m": round(rise, 1),
            "way_round_terraces_xy_m": [[round(x - half), round(half - y)] for x, y in zones.get("terraces", [])],
            "island_sites": pad_stats,
            "plateau_island": plat_stats,
            "infill_km2": round(infill_km2, 1),
            "ridge": rep,
            "volcano": vol_stats,
            "plateau_island_xy_m": None if pl is None else [round(pl["cx"] - half), round(half - pl["cy"])],
            "tombolos": n_tomb,
            "tombolos_xy_m": [[round(x - half), round(half - y)] for x, y in necks],
            "karst_islets_xy_m": None if karst_xy is None else [round(karst_xy[0] - half), round(half - karst_xy[1])],
            "lagoon_island": bool(hong.any()),
            "coral_cays_xy_m": [[round(x - half), round(half - y)] for x, y in cays],
            "water_bodies": int(nw),
            "edge_land_km2": round(edge_land, 3),
            "deep_harbours_xy_m": [[round(x * PX_FINE - half), round(half - y * PX_FINE)] for x, y in sites],
            "islets_layer_km2": round(float(isl.sum()) * PX_FINE ** 2 / 1e6, 2),
        },
    )
