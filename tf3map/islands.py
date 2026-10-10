"""South-East Asian tropical islands (theme "islands").

A composite archipelago at the scale of one Very Large map (16.4 km), built
from landforms that occur together on SE Asian islands:
- the main island (granite / old sediments, ~85-105 km^2) divided along its
  long axis by a continuous ridge (Taiwan's Central Range, the Kowloon
  ridge): off-centre, with a steep windward side (headlands, pocket plains
  in its bays, a coastal strip near an open end) and a broad leeward side
  (coastal strand plain, alluvial basins between granite massifs, as on
  Koh Samui or Phuket); the crest stays high, has 0-2 high passes, and at
  one or both ends drops to a lowland gap, the way round;
- other islands of one landform each, standing off-centre on a flat apron
  (beach-ridge plain) on their sheltered side: a second granite island
  (Koh Tao, Lamma), granite islets, a limestone plateau island with sea
  escarpment (Nusa Penida), sand tombolos and a broad isthmus (Koh Nang Yuan,
  Phi Phi Don);
- sea karst in the most sheltered bay (Phang Nga, El Nido): sheer limestone
  islets and stacks and a limestone island ringed round a lagoon open to
  the sea (Koh Hong); coral cays on reef platforms;
- fringing reefs on gentle coasts, natural deep-water harbours;
- optionally (isl_volcano) a compact stratovolcano with a lava-fan apron,
  joined by a saddle (Camiguin) or across a deep strait (Banda Api).

Pipeline (generate): layout -> landscape evolution graded to the paleo
coast -> sea-level rise to the target water share (the volcano to come
counts as land) -> inlet infill (strand plain, bay-head plains, narrow arms
and closed-off water silted up) -> volcano placed -> evolution after the
rise (fills held) -> relief raise -> ridge kept a barrier (ensure_ridge)
and pass approaches graded (pass_valleys) -> alluvial plains with fans,
aprons and knolls (alluvial_fill) and the way round (ensure_route_round) ->
4 m upsampling (+ volcano) -> sea from the 0 m contour -> plain texture ->
rounded crests -> fine incision -> craters -> tombolos -> reef sea floor and
harbours, pits filled -> beach faces -> sea karst with a lagoon island,
coral cays -> land floor, slope cap -> report (ridge_report) and export. No rivers: nothing is carved below 0 m inland,
and narrow drowned valleys (which read as rivers) are filled. No land
tower karst and no Danxia (those belong to the South China ria coast).
"""
import math
import os

import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage

from . import xp
from .coast import _shelter, open_diagonals, sea_from_contour, sea_geodesic
from .common import PX_FINE, UPSAMPLE, log
from .evolve import evolve
from .kernels import diffuse, flow_routing, priority_flood
from .landforms import KARST_DEFAULTS, karst_islands
from .noise import smoothstep, spectral_noise, white_noise
from .render import colorize

from .island_params import ISLAND_OVERRIDES, ISLAND_PARAMS  # noqa: F401  (the theme's parameters)


def _rng(seed, tag):
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, tag])


# ---------------------------------------------------------------- volcano geometry

def volcano_spec(rng, P):
    """Random stratovolcano. The profile h = zb + (H0 - zb) (1 - r/Rb)^p
    (concave up: the upper flanks slope s_top = p (H0 - zb) / Rb, the lower
    flanks flatten out) reaches the base depth zb at the base radius Rb;
    its apex H0 is truncated by the summit crater, whose rim stands at H
    (volc_h_*). Round its toe (r_toe) a lava-fan apron of slope s_a runs
    W_a out to the coast at r_c (before the lobes)."""
    H = rng.uniform(P["volc_h_min"], P["volc_h_max"])
    s_top = math.tan(math.radians(rng.uniform(P["volc_top_deg_min"], P["volc_top_deg_max"])))
    p = rng.uniform(P["volc_p_min"], P["volc_p_max"])
    zb = P["volc_base_z"]
    rcr = rng.uniform(P["volc_crater_r_min"], P["volc_crater_r_max"])
    H0 = H
    for _ in range(8):                      # apex such that the rim is at H
        Rb = p * (H0 - zb) / s_top
        H0 = zb + (H - zb) / (1.0 - rcr / Rb) ** p
    Rb = p * (H0 - zb) / s_top
    # the lava-fan apron (ring plain): a gentle ramp from the cone's toe to
    # the coast, where the towns ring the volcano (Ternate, Bali)
    s_a = rng.uniform(P["volc_apron_s_min"], P["volc_apron_s_max"])
    W_a = rng.uniform(P["volc_apron_w_min"], P["volc_apron_w_max"])
    h_toe = s_a * W_a
    r_toe = Rb * (1.0 - ((h_toe - zb) / (H0 - zb)) ** (1.0 / p))
    r_c = r_toe + W_a
    k = np.arange(2, 10)
    lobe_a = rng.uniform(0.3, 1.0, k.size) / k ** 0.6
    lobe_a *= 0.5 * P["volc_lobe"] / np.sqrt((lobe_a ** 2).sum() / 2)
    return dict(H=H, H0=H0, p=p, s_top=s_top, zb=zb, Rb=Rb, r_c=r_c, s_a=s_a, W_a=W_a, r_toe=r_toe,
                lobe_k=k, lobe_a=lobe_a, lobe_ph=rng.uniform(0, 2 * math.pi, k.size),
                crater_r=rcr, crater_d=rng.uniform(P["volc_crater_d_min"], P["volc_crater_d_max"]),
                crater_tilt=rng.uniform(0, 2 * math.pi), seed=int(rng.integers(1 << 30)))


def _lobes(th, v):
    out = np.zeros_like(th)
    for k, a, ph in zip(v["lobe_k"], v["lobe_a"], v["lobe_ph"]):
        out += a * np.cos(k * th + ph)
    return out


# ---------------------------------------------------------------- layout

def _se_area(n):
    """Area of the superellipse |x|^n + |y|^n = 1 (pi for n = 2)."""
    return 4.0 * math.gamma(1.0 + 1.0 / n) ** 2 / math.gamma(1.0 + 2.0 / n)


def _ellipse_land(X, Y, c, phi, La, Lb, bend, nz, amp, n_se=2.0):
    """Main-island land potential (< 1 = land; a noisy, bent superellipse
    of exponent n_se) and its frame (a along the axis, b across)."""
    ca, sa = math.cos(phi), math.sin(phi)
    a = (X - c[0]) * ca + (Y - c[1]) * sa
    b = -(X - c[0]) * sa + (Y - c[1]) * ca
    b = b - bend * Lb * ((a / La) ** 2 - 0.33)
    e = (np.abs(a / La) ** n_se + np.abs(b / Lb) ** n_se) ** (1.0 / n_se) + amp * nz
    return e, a, b


def make_island_layout(nc, rng, dxc, P, water=0.57):
    """Paleo land/sea, uplift, erodibility, initial surface and zones of the
    island group on the coarse grid. Returns ocean, U, K, h0, zones.

    The main island (a noisy, bent superellipse sized so that, after the
    rise, the land share is about 1 - water, if it fits the map with
    isl_edge_margin of sea round it) is divided along its long axis by a
    continuous ridge (Taiwan's Central Range, the Kowloon ridge): off-centre,
    so one side is steep (windward) and the other has a broad coastal plain;
    it stays high over most of the island, has 0-2 passes, and at one or
    both ends drops to a lowland gap so routes can go round. Granite hill
    massifs with lowland basins between them fill both sides. Around it: an
    optional stratovolcano (isl_volcano; joined by a saddle or across a
    strait), a second granite island with a plain on one side, an optional
    limestone plateau island (a tilted block the evolution dissects) and
    granite islets. zones: hill, mtn (the ridge core), plat, karst, kd,
    s_c, dist_in, plain, spine, d_sp (m across the ridge line), main_land,
    sat_land, volcano (spec or None), plateau (spec or None), sats, main
    (frame), ridge (ends, passes)."""
    side = (nc - 1) * dxc
    seeds = rng.integers(0, 2 ** 62, size=8)
    g = np.random.default_rng(seeds[0])              # geometry
    gn = np.random.default_rng(seeds[1])             # outline and zone noise
    gu = np.random.default_rng(seeds[2])             # uplift and rock noise
    gs = np.random.default_rng(seeds[3])             # other islands
    gr = np.random.default_rng(seeds[5])             # ridge ends and passes
    gp = np.random.default_rng(seeds[6])             # plateau island
    yy, xx = np.mgrid[0:nc, 0:nc].astype(np.float64)
    X, Y = xx * dxc, yy * dxc
    C = np.array([side / 2, side / 2])

    vol = bool(P["isl_volcano"])
    v = volcano_spec(np.random.default_rng(seeds[4]), P) if vol else None
    joined = vol and bool(g.random() < P["volc_joined"])
    r_out = v["r_c"] * (1.0 + P["volc_lobe"]) if vol else 0.0
    a_volc = math.pi * v["r_c"] ** 2 if vol else 0.0
    want_plateau = bool(P["isl_plateau"]) and g.random() < P["isl_plateau_p"]

    # outline noise: broad lobes and peninsulas plus smaller headlands
    nz = (spectral_noise(nc, gn, beta=3.0, lmax=7000 / dxc, lmin=1500 / dxc, pad=1.3)
          + 0.4 * spectral_noise(nc, gn, beta=2.5, lmax=2000 / dxc, lmin=500 / dxc, pad=1.3))
    nz /= nz.std()
    # bays may cut deep, bulges stay moderate (they decide what fits the map)
    nz = np.clip(nz, -1.2, 2.2)
    amp = P["isl_outline"]
    margin = P["isl_edge_margin"]
    st = 8                                            # coarse search grid
    Xs, Ys, nzs = X[::st, ::st], Y[::st, ::st], nz[::st, ::st]
    d_edge_s = np.minimum(np.minimum(Xs, side - Xs), np.minimum(Ys, side - Ys))

    # main island area: what the land share leaves after the volcano and
    # the other islands, plus what the rise will drown
    other = P["isl_other_area"] + (P["isl_plateau_area"] if want_plateau else 0.0)
    a_main = ((1.0 - water) * side ** 2 - a_volc * (0.7 if joined else 1.0) - other) * P["isl_drown"]
    n_se = g.uniform(P["isl_se_min"], P["isl_se_max"])

    def config(s, phi, asp, psi, strait, bend, jit, grid):
        Xg, Yg, nzg = grid
        La = s * math.sqrt(a_main * asp / _se_area(n_se))
        Lb = La / asp
        u = np.array([math.cos(phi + psi), math.sin(phi + psi)])
        if vol:
            re = La * Lb / (abs(Lb * math.cos(psi)) ** n_se + abs(La * math.sin(psi)) ** n_se) ** (1.0 / n_se)
            # the paleo coast recedes with the rise; the strait is set
            # exactly after the coarse stages (place_volcano)
            D = 0.9 * re + v["r_c"] + (strait if not joined else -P["volc_overlap"] * v["r_c"])
            w_v = a_volc / (a_volc + math.pi * La * Lb)
        else:
            D, w_v = 0.0, 0.0
        cm = C + jit - u * D * w_v
        cv = cm + u * D
        e, a, b = _ellipse_land(Xg, Yg, cm, phi, La, Lb, bend, nzg, amp, n_se)
        dv = np.hypot(Xg - cv[0], Yg - cv[1]) if vol else np.full(Xg.shape, 1e9)
        if vol and not joined:
            e = e + 2.0 * smoothstep(v["r_c"] + strait + 500.0, v["r_c"] + 0.6 * strait, dv)
        return dict(La=La, Lb=Lb, cm=cm, cv=cv, u=u, e=e, a=a, b=b, dv=dv)

    def fits(c):
        cv = c["cv"]
        return (not ((c["e"] < 1.0) & (d_edge_s < margin)).any()
                and (not vol or min(cv[0], side - cv[0], cv[1], side - cv[1]) > r_out + 0.85 * margin))

    best = None
    for trial in range(80):
        phi = g.uniform(0, math.pi)
        asp = g.uniform(P["isl_aspect_min"], P["isl_aspect_max"])
        psi, strait = 0.0, 0.0
        if joined:
            psi = g.choice([0.0, math.pi]) + g.normal(0, 0.45)
        elif vol:
            psi = g.choice([0.5 * math.pi, -0.5 * math.pi, 0.0, math.pi], p=[0.35, 0.35, 0.15, 0.15]) \
                + g.normal(0, 0.35)
            strait = g.uniform(P["volc_strait_min"], P["volc_strait_max"])
        # a separate volcano beside the island sits in its concave side
        # (the island wraps round the strait, as Lonthor round Banda Api)
        bend = P["isl_bend"] * g.uniform(-1, 1)
        if vol and not joined and abs(math.sin(psi)) >= 0.5:
            bend = P["isl_bend"] * g.uniform(0.3, 1.0) * float(np.sign(math.sin(psi)))
        jit = g.normal(0, 500.0, 2)
        lo, hi = 0.5, 1.15                     # bisection on the island's scale
        for it in range(9):
            s = 0.5 * (lo + hi)
            ok = fits(config(s, phi, asp, psi, strait, bend, jit, (Xs, Ys, nzs)))
            lo, hi = (s, hi) if ok else (lo, s)
        c = config(lo, phi, asp, psi, strait, bend, jit, (Xs, Ys, nzs))
        if (c["e"] < 1.0).any() and fits(c):
            score = (c["e"] < 1.0).sum() * (0.92 + 0.16 * g.random())
            if best is None or score > best[0]:
                best = (score, dict(s=lo, phi=phi, asp=asp, psi=psi, strait=strait, bend=bend, jit=jit))
    if best is None:
        raise RuntimeError("island layout: no configuration fits the map")
    m = best[1]
    c = config(m["s"], m["phi"], m["asp"], m["psi"], m["strait"], m["bend"], m["jit"], (X, Y, nz))
    phi, La, Lb, cm, cv = m["phi"], c["La"], c["Lb"], c["cm"], c["cv"]
    e, a, b, dv = c["e"], c["a"], c["b"], c["dv"]
    main_land = e < 1.0
    lab, nl = ndimage.label(main_land, structure=np.ones((3, 3)))
    if nl > 1:
        sizes = np.bincount(lab.ravel())[1:]
        main_land = lab == int(np.argmax(sizes)) + 1
    main_land = ndimage.binary_fill_holes(main_land)

    # ---- the other islands
    d_main = ndimage.distance_transform_edt(~main_land) * dxc
    d_edge = np.minimum(np.minimum(X, side - X), np.minimum(Y, side - Y))
    # small-scale shape for the islets: headlands, coves, several summits
    nz_s = spectral_noise(nc, gs, beta=2.6, lmax=700 / dxc, lmin=150 / dxc, pad=1.3)
    nz_u = spectral_noise(nc, gs, beta=2.6, lmax=900 / dxc, lmin=200 / dxc, pad=1.3)
    sats = []
    sat_pot = np.full((nc, nc), np.inf)
    sat_u = np.zeros((nc, nc))
    sat_plain = np.zeros((nc, nc))

    def add_islet(sx, sy, R, el, u, apron=0.0):
        """An island of one landform: a granite dome, standing off-centre
        on a flat apron (beach-ridge / raised-reef plain) that covers about
        `apron` of it on its sheltered side, facing the main island."""
        nonlocal sat_pot, sat_u, sat_plain
        ang = gs.uniform(0, math.pi)
        da = (X - sx) * math.cos(ang) + (Y - sy) * math.sin(ang)
        db = -(X - sx) * math.sin(ang) + (Y - sy) * math.cos(ang)
        pot = np.hypot(da / (R * el), db * el / R) + 0.25 * nz + 0.18 * nz_s
        uu = np.where(pot < 1.0, u * np.exp(-np.clip(pot, 0, 1) ** 2 * 1.5) * np.clip(0.75 + 0.35 * nz_u, 0.3, 1.4), 0.0)
        if apron > 0:
            pa = math.atan2(cm[1] - sy, cm[0] - sx) + gs.uniform(-0.9, 0.9)
            pr = ((X - sx) * math.cos(pa) + (Y - sy) * math.sin(pa)) / R + 0.3 * nz
            f0 = 1.0 - 2.0 * apron                    # share of a disc beyond x = f0 R ~ apron
            low = smoothstep(f0 - 0.3, f0 + 0.2, pr)
            uu *= 1.0 - 0.92 * low
            sat_plain = np.maximum(sat_plain, np.where(pot < 1.0, low, 0.0))
        sat_pot = np.minimum(sat_pot, pot)
        sat_u = np.maximum(sat_u, uu)
        sats.append((sx, sy, R))

    def free_space(gap):
        f = np.minimum(d_main - gap, d_edge - margin)
        if vol:
            f = np.minimum(f, dv - r_out - gap)
        for sx, sy, sr in sats:
            f = np.minimum(f, np.hypot(X - sx, Y - sy) - sr * 1.3 - gap)
        if plateau is not None:
            f = np.minimum(f, np.hypot(X - plateau["cx"], Y - plateau["cy"]) - plateau["R"] * 1.4 - gap)
        return f

    plateau = None
    # a second granite island (Koh Tao, Lamma) in the largest free space,
    # with a coastal plain on one side
    free = free_space(P["isl2_gap"])
    if free.max() > P["isl2_r_min"] / 0.8:
        cand = np.flatnonzero((free > 0.92 * free.max()).ravel())
        j = cand[gs.integers(cand.size)]
        jy, jx = divmod(j, nc)
        R2 = min(0.8 * free[jy, jx], P["isl2_r_max"])
        add_islet(jx * dxc, jy * dxc, R2, gs.uniform(1.0, 1.5), P["isl2_u"], gs.uniform(0.35, 0.5))
    # the limestone plateau island (Nusa Penida) in the next largest space
    if want_plateau:
        free = free_space(P["isl2_gap"])
        if free.max() > P["isl_plateau_r_min"] * 1.25:
            cand = np.flatnonzero((free > 0.9 * free.max()).ravel())
            j = cand[gp.integers(cand.size)]
            jy, jx = divmod(j, nc)
            Rp = min(free[jy, jx] / 1.25, P["isl_plateau_r_max"])
            plateau = plateau_spec(gp, jx * dxc, jy * dxc, Rp, P)
            pnz = spectral_noise(nc, gp, beta=2.5, lmax=2500 / dxc, lmin=300 / dxc, pad=1.3)
            pmask = ndimage.binary_fill_holes(plateau_mask((nc, nc), plateau, dxc, pnz))
            plateau["mask"] = pmask
            plateau["t"] = _plateau_t((nc, nc), pmask, plateau, dxc)
    # granite islets
    n_sat = int(gs.integers(P["sat_n_min"], P["sat_n_max"] + 1))
    for i in range(n_sat):
        R = gs.uniform(P["sat_r_min"], P["sat_r_max"])
        # the first one close in: a tombolo candidate
        gmin, gmax = (P["sat_gap_min"], P["sat_gap_min"] + 450.0) if i == 0 else \
            (P["sat_gap_min"] + 250, P["sat_gap_max"])
        ok = (d_main > gmin + R) & (d_main < gmax + R) & (d_edge > margin + R)
        if vol:
            ok &= dv > r_out + 700.0 + R
        for sx, sy, sr in sats:
            ok &= np.hypot(X - sx, Y - sy) > sr + R + 900.0
        if plateau is not None:
            ok &= np.hypot(X - plateau["cx"], Y - plateau["cy"]) > plateau["R"] * 1.4 + R + 700.0
        cand = np.flatnonzero(ok[::4, ::4].ravel())
        if cand.size == 0:
            continue
        j = cand[gs.integers(cand.size)]
        jy, jx = divmod(j, ok[::4, ::4].shape[1])
        # islets big enough for a village or an industry stand on an apron
        add_islet(jx * 4 * dxc, jy * 4 * dxc, R, gs.uniform(1.0, 1.6), P["sat_u"],
                  gs.uniform(0.3, 0.45) if R >= P["sat_apron_r"] else 0.0)
    sat_land = sat_pot < 1.0

    pm = plateau["mask"] if plateau is not None else np.zeros((nc, nc), bool)
    ocean = ~(main_land | sat_land | pm)
    ocean |= d_edge < 0.55 * margin
    land = ~ocean
    dist_in = ndimage.distance_transform_edt(land) * dxc

    # ---- the dividing ridge: off-centre towards the steep (windward) side
    sig = float(g.choice([-1.0, 1.0]))
    if vol and not joined and abs(math.sin(m["psi"])) > 0.4:
        # the steep side faces a separate volcano: a strait between steep
        # shores (Banda Neira), not a plain
        sig = float(np.sign(math.sin(m["psi"])))
    wob = spectral_noise(nc, gn, beta=3.0, lmax=6000 / dxc, lmin=2000 / dxc, pad=1.3,
                         aniso=(phi + math.pi / 2, 3.0))
    # across the ridge line; towards the ends the line comes back to the
    # island's axis (the island narrows), so the ends have both sides
    a_n = a / La
    off = P["isl_spine_off"] * (1.0 - 0.8 * smoothstep(0.35, 0.9, np.abs(a_n)))
    d_sp = b - sig * off * Lb - 0.12 * Lb * wob
    steep = sig * d_sp > 0
    w = np.where(steep, P["isl_spine_w_steep"], P["isl_spine_w_broad"]) * Lb
    across = np.exp(-(d_sp / w) ** 2)
    # ends: an open end drops to a lowland gap (the way round), a closed
    # one runs out to a headland; at least one is open
    if joined:
        open_hi = math.cos(m["psi"]) > 0            # the end facing the volcano: the saddle
        ends = (not open_hi, open_hi)
        if gr.random() < P["ridge_both_open"]:
            ends = (True, True)
    else:
        ends = (True, True) if gr.random() < P["ridge_both_open"] else \
            ((True, False) if gr.random() < 0.5 else (False, True))
    e_open = [gr.uniform(P["ridge_end_min"], P["ridge_end_max"]) for _ in range(2)]
    # the gap must lie where the island is: an open end stops at least
    # ridge_gap_min (share of the half-length) before the ridge line leaves
    # the land (an off-centre line can reach the coast before the tip)
    line = main_land & (np.abs(d_sp) < 2.0 * dxc)
    lab_l, nl_l = ndimage.label(line, structure=np.ones((3, 3)))
    if nl_l:
        ci = lab_l[np.unravel_index(np.argmin(np.where(line, np.abs(a), np.inf)), a.shape)]
        on = lab_l == ci
        tips = (float(-a_n[on].min()), float(a_n[on].max()))
        e_open = [max(0.35, min(e, t - P["ridge_gap_min"])) for e, t in zip(e_open, tips)]
    lo_end = e_open[0] if ends[0] else 0.98
    hi_end = e_open[1] if ends[1] else 0.98
    along = smoothstep(lo_end + 0.12, lo_end, -a_n) * smoothstep(hi_end + 0.12, hi_end, a_n)
    # beyond an open end a lowland gap crosses the whole island (the way
    # round the ridge); past it the tip is lowland too or rises again into
    # a small hill massif
    # its edges wander strongly (two octaves), so no straight hill front
    gnz = (spectral_noise(nc, gr, beta=3.0, lmax=4000 / dxc, lmin=1000 / dxc, pad=1.3)
           + 0.5 * spectral_noise(nc, gr, beta=2.6, lmax=1200 / dxc, lmin=300 / dxc, pad=1.3))
    endlow = np.zeros_like(a_n)
    for side_open, e, x in ((ends[0], lo_end, -a_n), (ends[1], hi_end, a_n)):
        if not side_open:
            continue
        xx = x + 0.1 * gnz
        band = smoothstep(e + 0.06, e + 0.12, xx)
        if gr.random() < P["ridge_tip_massif"]:
            band *= 1.0 - smoothstep(e + 0.3, e + 0.38, xx)
        endlow = np.maximum(endlow, band)
    # passes: 0-2 high saddles in the crest
    u_p = gr.random()
    n_pass = 0 if u_p < P["ridge_p0"] else (1 if u_p < P["ridge_p0"] + P["ridge_p1"] else 2)
    passes = []
    for i in range(30):
        if len(passes) >= n_pass:
            break
        ap = gr.uniform(-lo_end + 0.15, hi_end - 0.15)
        if all(abs(ap - q) > 0.35 for q in passes):
            passes.append(ap)
    passf = np.ones_like(a)
    for ap in passes:
        passf *= 1.0 - P["ridge_pass_depth"] * np.exp(-((a - ap * La) / P["ridge_pass_w"]) ** 2)
    sad = spectral_noise(nc, gn, beta=2.6, lmax=5000 / dxc, lmin=1500 / dxc, pad=1.3,
                         aniso=(phi + math.pi / 2, 2.5))
    saddle = 1.0 - P["isl_saddle_depth"] * smoothstep(-0.2, 1.2, sad)
    # pocket plains along the steep side's coast: small bays with flat
    # floors between the spurs (Koh Phangan's east coast)
    steep_out = np.clip(sig * d_sp / ((1.0 - P["isl_spine_off"]) * Lb), 0.0, None)
    # near an open end a coastal strip runs along the steep side's foot (as
    # on Taiwan's east coast), so the way round reaches that side's bays
    wrap = smoothstep(P["ridge_wrap_w"] + 250.0, P["ridge_wrap_w"], dist_in) * main_land
    ew = np.zeros_like(a_n)
    if ends[0]:
        ew = np.maximum(ew, wrap * smoothstep(lo_end - P["ridge_wrap"], lo_end - P["ridge_wrap"] + 0.1, -a_n))
    if ends[1]:
        ew = np.maximum(ew, wrap * smoothstep(hi_end - P["ridge_wrap"], hi_end - P["ridge_wrap"] + 0.1, a_n))
    # the strip never erases the ridge's core, except close to the ridge's
    # end where it must join the gap
    near_end = np.zeros_like(a_n)
    if ends[0]:
        near_end = np.maximum(near_end, smoothstep(lo_end - 0.14, lo_end - 0.04, -a_n))
    if ends[1]:
        near_end = np.maximum(near_end, smoothstep(hi_end - 0.14, hi_end - 0.04, a_n))
    ew *= 1.0 - smoothstep(0.3, 0.6, across) * (1.0 - near_end)
    endlow = np.maximum(endlow, ew)
    pn = spectral_noise(nc, gn, beta=3.0, lmax=3500 / dxc, lmin=900 / dxc, pad=1.3)
    pocket = (smoothstep(0.4, 0.75, steep_out) * smoothstep(P["isl_pocket_q"] - 0.3, P["isl_pocket_q"] + 0.3, pn)
              * steep * main_land)
    spine = across * along * saddle * passf * (1.0 - 0.6 * pocket) * (1.0 - ew)
    # coastal plain: the outer part of the broad side
    broad_d = np.clip(-sig * d_sp / ((1.0 + P["isl_spine_off"]) * Lb), 0, None)
    plain = smoothstep(1.0 - P["isl_plain_frac"] - 0.15, 1.0 - P["isl_plain_frac"] + 0.2, broad_d)
    plain *= (~steep)
    # several separate plains (one town site each), not one long band:
    # hill spurs reach down between them ...
    pp = spectral_noise(nc, gn, beta=3.0, lmax=6000 / dxc, lmin=2000 / dxc, pad=1.3)
    qp = float(np.quantile(pp[main_land & (plain > 0.5)], P["isl_plain_gaps"])) if (plain > 0.5).any() else 0.0
    plain *= smoothstep(qp - 0.25, qp + 0.25, pp)
    # ... but a continuous coastal bench joins them round the spur toes
    bench = smoothstep(P["isl_bench_w"] + 200.0, P["isl_bench_w"], dist_in) * (~steep) * main_land
    plain = np.maximum(np.maximum(np.maximum(plain, bench), ew) * main_land, sat_plain)
    if plateau is not None:
        # its low coast: a coastal flat (terrace, beach)
        plateau["low"] = pm * (1.0 - smoothstep(0.05, 0.2, plateau["t"] + 0.05 * pp))
        plain = np.maximum(plain, plateau["low"])
    # granite hill massifs and the lowland basins between them (Phuket,
    # Koh Samui): the basins become flat valley plains and, at the coast,
    # bays with bay-head plains; they do not cut the ridge
    hm = (spectral_noise(nc, gn, beta=3.0, lmax=5000 / dxc, lmin=1200 / dxc, pad=1.3)
          + 0.35 * spectral_noise(nc, gn, beta=2.5, lmax=2000 / dxc, lmin=600 / dxc, pad=1.3))
    ml = main_land & (plain < 0.5)
    q = float(np.quantile(hm[ml], P["isl_frac_low"])) if ml.any() else -9.0
    core = smoothstep(0.3, 0.7, across * along)
    hill = (np.maximum(smoothstep(q - 0.3, q + 0.3, hm), core) * (1.0 - plain) * (1.0 - endlow)
            * (1.0 - 0.85 * pocket) * main_land)
    hill = np.maximum(hill, np.where(sat_land, 1.0 - 0.9 * sat_plain, 0.0))
    # lowland: its alluvial fill stands higher (alluvial_fill)
    low = np.clip(1.0 - hill, 0.0, 1.0) * (main_land | sat_land) * (1.0 - smoothstep(0.15, 0.4, spine))
    hn = spectral_noise(nc, gu, beta=2.6, lmax=5000 / dxc, lmin=1500 / dxc, pad=1.3)
    U = (P["isl_u_low"] + (P["isl_u_hill"] - P["isl_u_low"]) * hill * np.clip(1.0 + 0.35 * hn, 0.3, 2.0)
         + P["isl_u_spine"] * spine ** 1.5 * main_land + sat_u)
    if plateau is not None:
        # the limestone block: uplifted more on one side (the tilt); the
        # evolution dissects it, the cliff is cut after the rise
        tp = plateau["t"]
        U = np.where(pm, P["isl_plateau_u"] * (0.12 + 0.88 * tp) * (1.0 - 0.9 * plateau["low"]), U)
    U[ocean] = 0.0

    # erodibility: jointed granite with blotches, softer in the lowlands
    sw = spectral_noise(nc, gu, beta=2.5, lmax=4000 / dxc, pad=1.3)
    coord = ((X * math.cos(phi + 0.6) + Y * math.sin(phi + 0.6)) / 900.0) + 0.6 * sw
    blot = spectral_noise(nc, gu, beta=2.2, lmax=6000 / dxc, lmin=400 / dxc, pad=1.3)
    K = (P["k"] * np.exp(0.25 * np.sin(2 * math.pi * coord) + 0.3 * blot) * (1.0 + 0.6 * (1.0 - hill))
         * (1.0 - 0.25 * spine))

    n0 = np.abs(spectral_noise(nc, gu, beta=2.2, lmax=2000 / dxc, lmin=50 / dxc))
    h0 = 1.0 + P["plain_grad"] * dist_in + 2.0 * n0 + 20.0 * hill + 60.0 * spine
    if plateau is not None:
        K = np.where(pm, K * P["isl_plateau_k"], K)              # reef limestone: resistant
        h0 = np.where(pm, 5.0 + 0.5 * (plateau["h_high"] - plateau["h_low"]) * plateau["t"], h0)
    h0[ocean] = 0.0
    mtn = np.clip(2.0 * spine - 0.8, 0.0, 1.0) * main_land       # the ridge's core
    kd = P["kd"] + (P["kd_mtn"] - P["kd"]) * mtn
    s_c = np.full(kd.shape, math.tan(math.radians(P["s_c_deg"])))
    plat = np.zeros_like(hill)
    if plateau is not None:
        # an escarpment along its up-tilted coast: steeper slopes stand there
        # (limestone sea cliffs), here and in the 4 m incision (plat)
        plat = pm * smoothstep(0.5, 0.8, plateau["t"])
        s_c = np.where(plat > 0.3, math.tan(math.radians(P["isl_plateau_cliff_deg"])), s_c)
    if vol:
        v.update(cx=float(cv[0]), cy=float(cv[1]), joined=joined, strait=float(m["strait"]),
                 u=(float(c["u"][0]), float(c["u"][1])))
    zones = {"hill": hill, "mtn": mtn, "plat": plat, "karst": np.zeros_like(hill),
             "dist_in": dist_in, "kd": kd, "s_c": s_c, "plain": plain, "spine": spine, "d_sp": d_sp, "low": low,
             "endlow": endlow * main_land,
             "main_land": main_land, "sat_land": sat_land, "volcano": v, "plateau": plateau, "sats": sats,
             "main": dict(cx=float(cm[0]), cy=float(cm[1]), phi=phi, La=La, Lb=Lb, sig=sig, bend=m["bend"]),
             "ridge": dict(ends=ends, lo_end=lo_end, hi_end=hi_end, passes=passes)}
    return ocean, U, K, h0, zones


# ---------------------------------------------------------------- limestone plateau island

def plateau_spec(rng, cx, cy, R, P):
    """A limestone plateau island (Nusa Penida): its outline (radius R,
    elongation, angle), the direction of its tilt and its initial top
    (h_low on the low side, h_high on the up-tilted side)."""
    return dict(cx=float(cx), cy=float(cy), R=float(R), el=rng.uniform(1.0, 1.5), ang=rng.uniform(0, math.pi),
                tilt=rng.uniform(0, 2 * math.pi), h_low=rng.uniform(P["isl_plateau_h_low_min"], P["isl_plateau_h_low_max"]),
                h_high=rng.uniform(P["isl_plateau_h_high_min"], P["isl_plateau_h_high_max"]),
                seed=int(rng.integers(1 << 30)))


def plateau_mask(shape, p, dxc, nz=None):
    """Bool footprint of the plateau island on a grid of spacing dxc."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    X, Y = xx * dxc - p["cx"], yy * dxc - p["cy"]
    ca, sa = math.cos(p["ang"]), math.sin(p["ang"])
    da = X * ca + Y * sa
    db = -X * sa + Y * ca
    e = (np.abs(da / (p["R"] * p["el"])) ** 2.6 + np.abs(db * p["el"] / p["R"]) ** 2.6) ** (1 / 2.6)
    if nz is not None:
        e = e + 0.12 * nz
    return e < 1.0


def _plateau_t(shape, mask, p, dx):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    proj = (xx * dx - p["cx"]) * math.cos(p["tilt"]) + (yy * dx - p["cy"]) * math.sin(p["tilt"])
    pm = proj[mask]
    return np.clip((proj - pm.min()) / max(pm.max() - pm.min(), 1.0), 0.0, 1.0)


# ---------------------------------------------------------------- sea-level rise and infill

def volcano_disc(shape, v, dx, scale=1.0):
    """Bool mask (on a grid of spacing dx) of the volcano's land footprint."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    X, Y = xx * dx - v["cx"], yy * dx - v["cy"]
    r = np.hypot(X, Y)
    th = np.arctan2(Y, X)
    return r < v["r_c"] * scale * (1.0 + _lobes(th, v))


def transgress_islands(h, ocean_p, sea_frac, land_extra, P):
    """Sea-level rise (as coast.transgress) to `sea_frac` of the map under
    water, counting the cells of `land_extra` (the volcano to come) as land.
    Returns heights (sea level 0), sea mask and rise."""
    ny, nx = h.shape
    hf, _, _ = priority_flood(h.ravel(), ocean_p.ravel(), ny, nx, 1e-4)
    hf = hf.reshape(h.shape)
    vals = hf[~land_extra]
    q = float(np.clip(sea_frac * h.size / max(vals.size, 1), 0.0, 1.0))
    rise = float(np.clip(np.quantile(vals, q), P["slr_min"], P["slr_max"]))
    ocean = hf < rise
    return np.where(ocean, h, hf) - rise, ocean, rise


def _open(mask, r):
    """Morphological opening by a disk of radius r cells (via distance transforms)."""
    core = ndimage.distance_transform_edt(mask) > r
    return (ndimage.distance_transform_edt(~core) <= r) & mask


def _main_water(ocean):
    lab, n = ndimage.label(ocean, structure=np.ones((3, 3)))
    if n <= 1:
        return ocean
    sizes = np.bincount(lab.ravel())[1:]
    return lab == int(np.argmax(sizes)) + 1


def inlet_infill(hc, ocean, drowned, plain, dxc, seed, P):
    """Holocene infill after the rise, so bays end in beaches and no sea arm
    reads as a river. `drowned`: paleo land under the risen sea (bool);
    `plain`: coastal-plain zone weight. (0) Strand plain: on the coastal
    plain the drowned land is filled back to the paleo coast (beach-ridge
    plains, smooth sandy coasts). (1) Bay-head plains: in front of every
    valley draining at least bay_a_min, the drowned water within bay_len *
    sqrt(A km^2) (through the water) and shallower than the drowned valley
    floor there is filled, so the plain's front follows a depth contour
    across the bay. (2) Sea arms narrower than infill_w are silted up beyond
    a cove of infill_cove (dead ends only, not straits between islands).
    (3) Water cut off from the sea silts up. The fills rise from infill_z0
    at the new shore at infill_grad. Returns heights, sea mask and the
    filled cells."""
    ny, nx = hc.shape
    rng = _rng(seed, 0xBA1)
    h = hc.copy()
    oc = ocean.copy()
    z0 = P["infill_z0"]

    # (0) strand plain, where it joins land that stayed dry
    fill = drowned & (plain > 0.5)
    lab, nl = ndimage.label(fill, structure=np.ones((3, 3)))
    if nl:
        touch = np.unique(lab[ndimage.binary_dilation(~oc, structure=np.ones((3, 3))) & fill])
        fill = np.isin(lab, touch[touch > 0])

    # (1) bay-head plains in front of the valleys
    hf, order, _ = priority_flood(h.ravel(), oc.ravel(), ny, nx, 1e-4)
    rcv, dr, A = flow_routing(hf, oc.ravel(), order, ny, nx, dxc)
    rcv2 = rcv.reshape(ny, nx)
    A2 = A.reshape(ny, nx)
    ocf = oc.ravel()
    outlet = (~oc) & ocf[rcv].reshape(ny, nx) & (A2 >= P["bay_a_min"])
    oy, ox = np.nonzero(outlet)
    idx = np.argsort(-A2[oy, ox])
    depth = np.where(oc, -h, 0.0)
    taken = fill.copy()
    min_px = max(4, int(0.004e6 / dxc ** 2))
    for i in idx:
        y, x = oy[i], ox[i]
        ry, rx = divmod(int(rcv2[y, x]), nx)
        if taken[y, x] or taken[ry, rx]:
            continue
        a = A2[y, x]
        L = min(P["bay_len"] * math.sqrt(a / 1e6), P["bay_len_max"]) * rng.uniform(0.75, 1.25)
        rr = int((1.7 * L + 300.0) / dxc)
        y0, y1, x0, x1 = max(0, y - rr), min(ny, y + rr + 1), max(0, x - rr), min(nx, x + rr + 1)
        ow = oc[y0:y1, x0:x1]
        dwn = drowned[y0:y1, x0:x1]
        seeds = np.array([(ry - y0) * (x1 - x0) + (rx - x0)], np.int64)
        gd = sea_geodesic(ow, np.zeros(ow.shape), seeds, dxc, 1.0)
        dw = depth[y0:y1, x0:x1]
        ring = ow & dwn & (gd > 0.85 * L) & (gd < 1.15 * L)
        if not ring.any():
            d_l = P["bay_depth_max"]           # the bay is shorter than L
        else:
            # the drowned valley floor there (the deepest part across the bay)
            d_l = min(float(np.quantile(dw[ring], 0.9)), P["bay_depth_max"])
        f = ow & dwn & (dw <= d_l) & (gd < 1.6 * L)
        f = _open(f, P["bay_open"] / 2 / dxc) | (f & (gd < 2.5 * dxc))
        lab, nl = ndimage.label(f)
        if lab[ry - y0, rx - x0] == 0:
            continue
        f = lab == lab[ry - y0, rx - x0]
        if f.sum() < min_px:
            continue
        fill[y0:y1, x0:x1] |= f
        # outlets inside this fill are handled by it
        taken[y0:y1, x0:x1] |= ndimage.binary_dilation(f, iterations=2)
    # round the fills' outline (lobes and notches of the per-valley fills)
    fill = ((ndimage.gaussian_filter(fill.astype(np.float64), 1.5) > 0.5) | fill) & oc & drowned
    fill = ndimage.binary_opening(fill, iterations=1) | (fill & ndimage.binary_erosion(fill))
    oc &= ~fill

    # (2) narrow arms (dead ends only), beyond a short cove
    wide = _open(oc, P["infill_w"] / 2 / dxc)
    narrow = oc & ~wide
    if narrow.any():
        seeds = np.flatnonzero(wide.ravel())
        gd = sea_geodesic(oc, np.zeros(oc.shape), seeds.astype(np.int64), dxc, 1.0)
        lab_l, _ = ndimage.label(~oc, structure=np.ones((3, 3)))
        lab_n, nn = ndimage.label(narrow, structure=np.ones((3, 3)))
        # a narrow piece touching two different land masses is a strait
        dil = ndimage.grey_dilation(lab_l, size=3)
        ero = -ndimage.grey_dilation(-np.where(lab_l > 0, lab_l, 1 << 30), size=3)
        lo = ndimage.minimum(np.where(narrow, ero, 1 << 30), lab_n, np.arange(1, nn + 1))
        hi = ndimage.maximum(np.where(narrow, dil, 0), lab_n, np.arange(1, nn + 1))
        strait = np.concatenate([[False], np.asarray(hi) > np.asarray(lo)])
        arm = narrow & ~strait[lab_n] & (gd > P["infill_cove"])
        fill |= arm
        oc &= ~arm

    # (3) water cut off from the sea
    main = _main_water(oc)
    fill |= oc & ~main
    oc = main
    # the fills: a flat plain rising from z0 at the new shore
    d_sea = ndimage.distance_transform_edt(~oc) * dxc
    h = np.where(fill, np.maximum(z0 + P["infill_grad"] * np.minimum(d_sea, 2500.0), np.minimum(h, 0.0)), h)
    filled = fill
    return h, oc, filled


def place_volcano(v, hc, ocean_c, dxc, P):
    """Set the volcano's centre so that, against the coast after the rise
    and infill, a separate volcano faces the nearest island across a strait
    of v['strait'] m, and a joined one overlaps the main island by
    volc_overlap of its radius; it moves along the line from the main
    island and stays clear of the map edges. Islets the volcano would bury
    or crowd are sunk. Returns v (updated, with the gap reached), hc,
    ocean_c."""
    nc = hc.shape[0]
    side = (nc - 1) * dxc
    land = ~ocean_c
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    main_id = int(np.argmax(sizes)) + 1
    ref = (lab == main_id) if v["joined"] else land
    ys, xs = np.nonzero(ref)
    px_, py_ = xs * dxc, ys * dxc
    u = np.array(v["u"])

    def gap_at(cx, cy):
        dx, dy = px_ - cx, py_ - cy
        r = np.hypot(dx, dy)
        near = r < v["r_c"] * 1.4 + 4000.0
        if not near.any():
            return 1e9
        return float((r[near] - v["r_c"] * (1.0 + _lobes(np.arctan2(dy[near], dx[near]), v))).min())

    target = v["strait"] if not v["joined"] else -P["volc_overlap"] * v["r_c"]
    lo, hi = -6000.0, 6000.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if gap_at(v["cx"] + mid * u[0], v["cy"] + mid * u[1]) < target:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    # keep the coast clear of the map edges
    r_out = v["r_c"] * (1.0 + 1.1 * float(np.abs(v["lobe_a"]).sum()))
    lim = r_out + 0.85 * P["isl_edge_margin"]
    cx = float(np.clip(v["cx"] + t * u[0], lim, side - lim))
    cy = float(np.clip(v["cy"] + t * u[1], lim, side - lim))
    v = dict(v, cx=cx, cy=cy)
    v["gap"] = gap_at(cx, cy)
    # sink islets under or crowding the volcano
    disc = volcano_disc(hc.shape, v, dxc, 1.0)
    crowd = ndimage.binary_dilation(disc, iterations=int(400.0 / dxc))
    for i in range(1, nl + 1):
        if i == main_id:
            continue
        m = lab == i
        if (m & crowd).any():
            hc = np.where(m, -5.0, hc)
            ocean_c = ocean_c | m
    return v, hc, ocean_c


def _polar_field(rng, Mt, Mr, sig_t, sig_r):
    """Smooth Gaussian noise on a polar grid (Mr radii x Mt angles),
    periodic round the circle, correlation lengths sig_t and sig_r samples;
    normalised to std 1."""
    w = rng.standard_normal((Mr, Mt))
    f = ndimage.gaussian_filter(w, (sig_r, sig_t), mode=("nearest", "wrap"))
    return f / (f.std() + 1e-12)


def _polar_sample(f, r, th, dr):
    """Sample a polar field (rows = radius r / dr, columns = angle) at
    pixels with radius r and angle th (radians), bilinear, periodic in angle."""
    Mr, Mt = f.shape
    rows = np.clip(r / dr, 0.0, Mr - 1.001)
    cols = (th % (2 * math.pi)) / (2 * math.pi) * Mt
    fe = np.concatenate([f, f[:, :1]], axis=1)          # wrap column for interpolation
    return ndimage.map_coordinates(fe, [rows, cols], order=1, mode="nearest")


def build_volcano(h, v, px, P):
    """Add the stratovolcano to the 4 m heights `h`; returns the new
    heights, the footprint mask and info for the craters.

    The cone (volcano_spec) has lava-fan lobes on its lower flanks.
    Barrancos are the zero lines of a smooth noise field on a polar grid,
    stretched down the slope (volc_gully_lr): long radial gullies that
    wander, branch and die out irregularly, V-shaped, deepest on the steep
    mid-flank and shallowing into the apron, with smooth planezes between;
    finer generations start lower down (channels multiply down a divergent
    cone). Young lava flows run from flank vents down to the sea, bury the
    gullies they cross and end in lava deltas with steep fronts.
    Parasitic cinder cones (straight ~30 deg flanks) bury what lies under
    them; their craters and the summit crater are cut after the fine
    incision (which fills pits). The cone joins the terrain below with a
    smooth maximum."""
    n = h.shape[0]
    rng = np.random.default_rng([v["seed"], 1])
    H0, zb, p, Rb, rc = v["H0"], v["zb"], v["p"], v["Rb"], v["r_c"]
    Rext = Rb * (1.0 + 2.5 * P["volc_lobe"]) + 50.0
    cyp, cxp = v["cy"] / px, v["cx"] / px
    y0, y1 = max(0, int(cyp - Rext / px)), min(n, int(cyp + Rext / px) + 1)
    x0, x1 = max(0, int(cxp - Rext / px)), min(n, int(cxp + Rext / px) + 1)
    ny, nx = y1 - y0, x1 - x0
    m = max(ny, nx)
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    Y = Y * px - v["cy"]
    X = X * px - v["cx"]
    r = np.hypot(X, Y)
    th = np.arctan2(Y, X)
    # lava-fan lobes on the lower flanks, and broad differences between
    # the flanks (one side steeper, an older eroded sector) all the way up
    asym = np.zeros_like(th)
    for k in (1, 2, 3):
        asym += rng.normal(0.0, 0.05 / k) * np.cos(k * th + rng.uniform(0, 2 * math.pi))
    lob = _lobes(th, v) * smoothstep(0.25 * rc, 0.95 * rc, r) + asym * smoothstep(0.0, 0.3 * rc, r)
    re = r / (1.0 + lob)
    rho = re / Rb
    z0 = zb + (H0 - zb) * np.clip(1.0 - rho, 0.0, 1.0) ** p
    # the apron: a gentle ramp to the coast, steeper under water
    za = np.where(re < rc, v["s_a"] * (rc - re), -0.12 * (re - rc))
    ka = 8.0
    hk = np.clip(ka - np.abs(z0 - za), 0.0, None) / ka
    z0 = np.maximum(z0, za) + hk * hk * ka / 4.0
    del za, hk
    # the summit inside the crater rim: a low dome (the crater comes later)
    rcr = v["crater_r"]
    z0 = np.minimum(z0, v["H"] + 8.0 * np.clip(1.0 - (r / rcr) ** 2, 0.0, 1.0))
    slope0 = v["s_top"] * np.clip(1.0 - rho, 0.0, 1.0) ** (p - 1.0)

    # barrancos: zero lines of radially stretched polar noise, three generations
    Mt, Mr = 2048, 320
    dr = Rext / (Mr - 1)
    sf = 0.3 + 0.7 * smoothstep(0.03, 0.3, slope0)
    rt = v["r_toe"]
    # the barrancos shallow out to small channels across the apron
    fade = (0.08 + 0.92 * (1.0 - smoothstep(rt - 350.0, rt + 150.0, re))) * (1.0 - smoothstep(rc - 100.0, rc + 150.0, re))
    N0, D0, t0 = P["volc_gully_n"], P["volc_gully_d"], P["volc_gully_t"]
    depth = np.zeros_like(r)
    for N, D, head, lr, tt in ((N0, D0, 0.22 * rt, 1.0, t0), (2.3 * N0, 0.5 * D0, 0.35 * rt, 0.7, t0),
                               (5.0 * N0, 0.25 * D0, 0.5 * rt, 0.45, t0),
                               (14.0 * N0, 3.0, rcr + 100.0, 0.3, 0.5)):    # rills
        sig_t = Mt / (math.pi * N)
        f = _polar_field(rng, Mt, Mr, sig_t, lr * P["volc_gully_lr"] / dr)
        amp = _polar_field(rng, Mt, Mr, 2 * sig_t, 1.5 * P["volc_gully_lr"] / dr)
        nf = np.abs(_polar_sample(f, re, th, dr))
        a = 0.75 + 0.35 * np.clip(_polar_sample(amp, re, th, dr), -1.5, 1.5)
        # wider gullies (in noise units) near the summit: sharp ridges there
        t = tt * (1.0 + 0.6 * (1.0 - smoothstep(0.0, 0.6 * rt, re)))
        on = smoothstep(head, head + 0.15 * rt, re)
        if D < 5.0:                                    # rills: on the cone only
            on = on * smoothstep(rt, rt - 300.0, re)
        # incised: steep walls, a sharp shoulder, a narrow floor
        depth = np.maximum(depth, D * a * on * fade * sf * smoothstep(1.0, 0.3, nf / t))
        del f, amp, nf, a
    # no channel reaches below the sea: barrancos fade out above the shore
    depth *= smoothstep(2.0, 14.0, z0)
    z = z0 - depth
    # roughness, stronger on the steep upper cone
    rough = spectral_noise(m, rng, beta=2.2, lmax=150 / px, lmin=12 / px)[:ny, :nx]
    z += (0.3 + 2.0 * slope0) * 0.5 * rough * (rho < 1.0)
    lump = spectral_noise(m, rng, beta=2.5, lmax=200 / px, lmin=25 / px)[:ny, :nx]

    # young lava flows from flank vents into the sea
    nfl = int(rng.integers(P["volc_flows_min"], P["volc_flows_max"] + 1))
    flows = []
    fl = np.zeros_like(r)
    for i in range(nfl):
        th0 = rng.uniform(-math.pi, math.pi)
        if any(abs((th0 - f_["th"] + math.pi) % (2 * math.pi) - math.pi) < 0.8 for f_ in flows):
            continue
        r0 = rng.uniform(0.3, 0.6) * rt
        r1 = rc * (1.0 + _lobes(np.array([th0]), v)[0]) + rng.uniform(150.0, 450.0)
        T = rng.uniform(P["volc_flow_t_min"], P["volc_flow_t_max"])
        w1 = rng.uniform(P["volc_flow_w_min"], P["volc_flow_w_max"])
        w0 = 0.2 * w1
        # the axis wanders gently down the slope
        kk = rng.uniform(2.0, 4.0)
        ph = rng.uniform(0, 2 * math.pi)
        wob = 0.35 * w1 * np.sin(kk * math.pi * (re - r0) / (r1 - r0) + ph)
        dth = (th - th0 + math.pi) % (2 * math.pi) - math.pi
        s = np.abs(re * dth - wob)
        u = np.clip((re - r0) / (r1 - r0), 0.0, 1.2)
        w = w0 + (w1 - w0) * np.sqrt(np.clip(u, 0.0, 1.0))
        # rounded, lobate front (an elliptic cap), levees along the margins
        cap = 0.7 * w1
        q = np.sqrt((np.maximum(re - (r1 - cap), 0.0) / cap) ** 2 + (s / w) ** 2) * (1.0 + 0.1 * lump)
        q *= 1.0 + 0.12 * np.sin(5.0 * np.arctan2(s, np.maximum(re - (r1 - cap), 1e-3)) + ph)
        lat = smoothstep(1.0, 0.75, q) * (1.0 + 0.15 * np.exp(-((q - 0.82) / 0.07) ** 2))
        lon = smoothstep(r0 - 80.0, r0 + 500.0, re)       # tapering from the vent
        thick = T * (0.6 + 0.4 * u) * lat * lon
        fl = np.maximum(fl, thick)
        flows.append(dict(th=th0, r0=r0, r1=r1, T=T, w=w1))
    # aa lava: hummocky, rough surface
    z = np.where(fl > 0.05, np.maximum(z, z0 + fl * (1.0 + 0.08 * lump)), z)

    # parasitic cinder cones on the flanks
    cones = []
    nco = int(rng.integers(P["volc_cones_min"], P["volc_cones_max"] + 1))
    for i in range(30):
        if len(cones) >= nco:
            break
        rr = rng.uniform(0.35, 0.8) * rt
        ang = rng.uniform(0, 2 * math.pi)
        ccx, ccy = rr * math.cos(ang), rr * math.sin(ang)
        if any(math.hypot(ccx - c["x"], ccy - c["y"]) < 700.0 for c in cones):
            continue
        Hc = rng.uniform(P["volc_cone_h_min"], P["volc_cone_h_max"])
        Rc = Hc / 0.58 / 0.62
        rrim = 0.38 * Rc
        thc = np.arctan2(Y - ccy, X - ccx)
        d = np.hypot(X - ccx, Y - ccy) * (1.0 + 0.1 * np.cos(2 * thc + rng.uniform(0, 6.3))
                                          + 0.07 * np.cos(3 * thc + rng.uniform(0, 6.3)))
        t = np.clip((Rc - d) / (Rc - rrim), 0.0, 1.0)
        zc = Hc * (0.35 * t * t * (3.0 - 2.0 * t) + 0.65 * t)   # straight flanks, rounded foot and rim
        z = np.where(zc > 0, np.maximum(z, z0 + zc), z)
        cones.append(dict(x=ccx, y=ccy, H=Hc, R=Rc, r_rim=rrim))
    vz = np.where(rho < 1.0, z, -1e9)
    hb = h[y0:y1, x0:x1]
    k = 6.0
    hh = np.clip(k - np.abs(vz - hb), 0.0, None) / k
    out = h.copy()
    out[y0:y1, x0:x1] = np.maximum(hb, vz) + hh * hh * k / 4.0
    foot = np.zeros(h.shape, bool)
    foot[y0:y1, x0:x1] = (rho < 1.0) & (vz >= hb - 1.0) & ((re < rc + 60.0) | (fl > 1.0))
    info = dict(cones=[dict(c, x=c["x"] + v["cx"], y=c["y"] + v["cy"]) for c in cones], flows=flows)
    return out, foot, info


def volcano_craters(h, v, info, px, P):
    """Cut the summit crater (rim radius crater_r, depth crater_d, its centre
    a little off the cone's axis) and the cinder-cone craters (0.3 of the
    cone height) into the heights: bowls with a flat floor and inner walls
    up to ~40 deg, always dry (far above the water plane)."""
    n = h.shape[0]
    rng = np.random.default_rng([v["seed"], 2])
    off = 0.15 * v["crater_r"]
    craters = [(v["cx"] + off * math.cos(v["crater_tilt"]), v["cy"] + off * math.sin(v["crater_tilt"]),
                v["crater_r"], v["crater_d"])]
    for c in info["cones"]:
        craters.append((c["x"], c["y"], c["r_rim"] * rng.uniform(0.85, 1.05), 0.3 * c["H"] * rng.uniform(0.8, 1.2)))
    for cx, cy, rcr, D in craters:
        R = 1.8 * rcr + 3 * px
        y0, y1 = max(0, int((cy - R) / px)), min(n, int((cy + R) / px) + 2)
        x0, x1 = max(0, int((cx - R) / px)), min(n, int((cx + R) / px) + 2)
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64) * px
        th = np.arctan2(Y - cy, X - cx)
        irr = 1.0 + 0.1 * np.cos(2 * th + rng.uniform(0, 6.3)) + 0.06 * np.cos(3 * th + rng.uniform(0, 6.3))
        d = np.hypot(X - cx, Y - cy) / irr
        win = h[y0:y1, x0:x1]
        ring = (d >= rcr) & (d < rcr + 2 * px)
        if not ring.any():
            continue
        h_rim = float(np.percentile(win[ring], 30))
        t = np.clip(d / rcr, 0.0, 1.0)
        z_in = h_rim - D * (1.0 - t ** 2.5)
        # a breach: the rim is notched on one side
        tb = rng.uniform(-math.pi, math.pi)
        db = np.abs((th - tb + math.pi) % (2 * math.pi) - math.pi)
        notch = (h_rim - 0.55 * D) + D * np.clip(d / rcr - 1.0, 0.0, 1.0)
        breach = (db < 0.3) & (d < 1.6 * rcr)
        z_in = np.where(breach, np.minimum(np.where(d < rcr, z_in, np.inf), notch), z_in)
        inside = (d < rcr) | breach
        win[inside] = np.minimum(win[inside], z_in[inside])
    return h


def tombolos(h, ocean, avoid, px, P, seed):
    """Tie up to tombolo_n islets to a bigger island with a sand bar
    (tombolo): a gently bowed bar ~tombolo_h high, narrow in the middle and
    flaring where it meets the islands, where the gap is at most
    tombolo_len_max. The first, if at most tombolo_isthmus_len long, is a
    broad flat isthmus (half-width ~tombolo_isthmus_w). Bars that would cut off part of the sea are skipped;
    so are islets inside `avoid` (bool). Returns heights, sea mask and the
    number of bars."""
    rng = _rng(seed, 0x70B)
    land = ~ocean
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    if nl < 2:
        return h, ocean, 0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    order = np.argsort(-sizes)
    big = [int(b) for b in order[:3] if sizes[b] * px * px > 4e6] or [int(order[0])]
    cand = [i for i in range(1, nl + 1) if i not in big and 0.08e6 < sizes[i] * px * px < 4e6]
    if not cand:
        return h, ocean, 0
    bigm = np.isin(lab, big)
    d_big, (iy, ix) = ndimage.distance_transform_edt(~bigm, return_indices=True)
    dmin = np.asarray(ndimage.minimum(d_big, lab, cand)) * px
    pos = ndimage.minimum_position(d_big, lab, cand)
    del d_big
    main_before = _main_water(ocean)
    nb = 0
    for j in np.argsort(dmin):
        if nb >= P["tombolo_n"] or dmin[j] > P["tombolo_len_max"]:
            break
        if dmin[j] < 60.0:
            continue
        py, pxx = pos[j]
        if avoid is not None and avoid[py, pxx]:
            continue
        qy, qx = iy[py, pxx], ix[py, pxx]
        a = np.array([py, pxx], float)
        b = np.array([qy, qx], float)
        L = np.hypot(*(b - a)) * px
        dirv = (b - a) / max(np.hypot(*(b - a)), 1e-9)
        nrm = np.array([-dirv[1], dirv[0]])
        bow = rng.choice([-1.0, 1.0]) * rng.uniform(0.1, 0.2) * L / px
        # the first, if short enough, is a broad sandy isthmus with room for
        # a town (Phi Phi Don, Ton Sai); the others are narrow sand bars
        isthmus = nb == 0 and L <= P["tombolo_isthmus_len"]
        w_mid = rng.uniform(0.85, 1.25) * (P["tombolo_isthmus_w"] if isthmus else P["tombolo_w"])
        flare = 1.6 if isthmus else P["tombolo_flare"]
        crest_h = P["tombolo_h"] * (1.3 if isthmus else 1.0)
        wmax = w_mid * flare
        # its ends tuck into both islands, so the flared caps lie mostly
        # under their land and the bar meets their shores
        a = a - dirv * 0.8 * wmax / px
        b = b + dirv * 0.8 * wmax / px
        # the bar: a smooth union of discs along the bowed centre line
        tt = np.linspace(0.0, 1.0, 160)
        pts = a[None] + (b - a)[None] * tt[:, None] + nrm[None] * (bow * np.sin(np.pi * tt))[:, None]
        ws = w_mid * (1.0 + (flare - 1.0) * (2.0 * tt - 1.0) ** 4)
        cs = crest_h * (1.0 + 0.12 * np.sin(2 * np.pi * tt * rng.uniform(1.5, 3.0) + rng.uniform(0, 6.3)))
        mrg = int(1.2 * wmax / px) + 5
        y0 = max(0, int(pts[:, 0].min()) - mrg)
        y1 = min(h.shape[0], int(pts[:, 0].max()) + mrg)
        x0 = max(0, int(pts[:, 1].min()) - mrg)
        x1 = min(h.shape[1], int(pts[:, 1].max()) + mrg)
        Yw, Xw = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        pw = 4 if isthmus else 2
        zb = np.full(Yw.shape, -1e9)
        for (py_, px2), wi, ci in zip(pts, ws, cs):
            dd = np.hypot(Yw - py_, Xw - px2) * px
            zb = np.maximum(zb, ci * (1.0 - (dd / wi) ** pw))
        hn = h.copy()
        hn[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1], zb)
        on = ocean & (hn < 0)
        # the sea must stay one body: the bar may not cut a bay off
        if (main_before & ~_main_water(on) & on).any():
            continue
        h, ocean = hn, on
        main_before = _main_water(ocean)
        nb += 1
    return h, ocean, nb


def _harbour_weight(ocean, dmid, site, R, px_c):
    """Weight (0-1, coarse grid) of a natural deep: a bowl round `site`
    through the water, plus a trough down mid-water to the open deep
    water (more than 900 m from land)."""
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
        path = [(py, pxx)]
        for _ in range(4 * nyc):
            best = (gf[py, pxx], py, pxx)
            for ddy in (-1, 0, 1):
                for ddx in (-1, 0, 1):
                    qy, qx = py + ddy, pxx + ddx
                    if 0 <= qy < nyc and 0 <= qx < nxc and gf[qy, qx] < best[0]:
                        best = (gf[qy, qx], qy, qx)
            if best[1:] == (py, pxx):
                break
            py, pxx = best[1], best[2]
            path.append((py, pxx))
        path = np.array(path[::-1])
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))]) * px_c
        sig = 200.0 + 0.15 * arc
        on = np.ones(ocean.shape, bool)
        on[path[:, 0], path[:, 1]] = False
        dp, (jy, jx) = ndimage.distance_transform_edt(on, return_indices=True)
        amap = np.zeros(ocean.shape)
        amap[path[:, 0], path[:, 1]] = sig
        wgt = np.maximum(wgt, np.where(ocean, np.exp(-(dp * px_c / np.maximum(amap[jy, jx], 1.0)) ** 2), 0.0))
    return wgt


def harbours(h, ocean, v, vfoot, px, P):
    """Natural deep-water harbours, chosen on a 16 m grid: the strait
    between a separate volcano and its neighbour (Banda Neira), and the
    most sheltered rocky bay (always one harbour; a second only if it is
    sheltered). Returns the weight field (4 m), the sites (x, y in 4 m
    pixels) and the 16 m shelter field."""
    s = 4
    n = h.shape[0]
    oc = ocean[::s, ::s]
    pc = px * s
    land = ~oc
    with xp.cpu(not xp.big(oc)):
        shel = xp.host(_shelter(land, int(2500.0 / pc)))
    dc = ndimage.distance_transform_edt(oc) * pc
    hl = h[::s, ::s]
    gy, gx = np.gradient(ndimage.gaussian_filter(np.where(land, hl, 0.0), 2.5), pc)
    _, (iy, ix) = ndimage.distance_transform_edt(oc, return_indices=True)
    rock = smoothstep(0.08, 0.35, np.hypot(gx, gy)[iy, ix])
    sites = []
    wgt = np.zeros(oc.shape)
    vf = vfoot[::s, ::s] & land
    if v is not None and not v["joined"] and vf.any():
        # the strait: water between the volcano and the nearest other land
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
    w = ndimage.zoom(wgt, s, order=1, grid_mode=True, mode='nearest')[:n, :n]
    w = np.pad(w, ((0, n - w.shape[0]), (0, n - w.shape[1])), mode='edge')
    return np.where(ocean, w, 0.0), sites, shel


@xp.stage
def reef_seabed(h, ocean, gap, harb, shel, nW, nF, nD, nB, nP, px, P):
    """Sea floor of a tropical island group: fringing reefs along gentle
    coasts (a reef flat reef_flat_* deep out to reef_w_* from the shore,
    the drop-off to reef_drop_* over reef_front_w, then the fore-reef slope
    to the deep water), with gaps in front of valleys (`gap`, 0-1),
    harbours (`harb`) and rocky shores (no reef off cliffs); elsewhere a
    shelf ~sea_shelf_w wide falling to sea_shelf_d, then a step down to
    sea_deep_* (the native generator: -4 m at 200 m, -8 at 400, then
    -30/-50), deeper inshore off rock. Harbours are deep close to shore.
    Shelves and reefs are wide in sheltered water and narrow on exposed
    coasts (`shel`: share of directions with land within 2.5 km). The n*
    arguments are smooth noise fields (4 m, ~N(0, 1)) for the reef width,
    flat depth, drop depth, deep-water depth and patchiness. Returns the
    heights and the reef weight."""
    X = xp.np
    oc = xp.dev(ocean)
    hd = xp.dev(h)
    d, (iy, ix) = xp.edt(oc, return_indices=True)
    d *= px
    land = ~oc
    gy, gx = X.gradient(xp.gaussian_filter(X.where(land, hd, 0.0), 40.0 / px), px)
    rock = smoothstep(0.1, 0.4, X.hypot(gx, gy)[iy, ix])
    del gy, gx, iy, ix
    # broad: rock is read at the nearest shore pixel, whose Voronoi cells
    # would otherwise show as straight seams in the floor
    rock = xp.gaussian_filter(rock, 150.0 / px)

    def u(f):                              # soft: no clamped flat floors
        return 0.5 + 0.5 * X.tanh(xp.dev(f) / 1.1)

    sh = X.clip(xp.dev(shel), 0.0, 1.0)
    W = (P["reef_w_min"] + (P["reef_w_max"] - P["reef_w_min"]) * u(nW)) * (0.55 + 0.9 * sh)
    zf = P["reef_flat_min"] + (P["reef_flat_max"] - P["reef_flat_min"]) * u(nF)
    zd = P["reef_drop_min"] + (P["reef_drop_max"] - P["reef_drop_min"]) * u(nD)
    # the deep water deepens steadily offshore (no moat at the reef foot)
    zdeep = (P["sea_deep_min"] + 0.35 * (P["sea_deep_max"] - P["sea_deep_min"]) * u(nB)
             + 0.65 * (P["sea_deep_max"] - P["sea_deep_min"]) * smoothstep(400.0, 2500.0, d))
    harb = xp.dev(harb)
    c0 = 2.0 * (P["reef_cover"] - 0.5)
    Rw = (smoothstep(-0.25 - c0, 0.25 - c0, xp.dev(nP)) * (1.0 - rock) * (1.0 - xp.dev(gap))
          * (1.0 - smoothstep(0.1, 0.5, harb)))
    # without a reef: shelf, step, deep water; deeper inshore off rock
    sw = P["sea_shelf_w"] * (1.0 - 0.6 * rock) * (0.6 + 0.8 * u(nW)) * (0.3 + 1.4 * sh)
    z_nr = (0.15 + (P["sea_shelf_d"] - 0.15) * X.clip(d / sw, 0.0, 1.0) ** 0.85
            + (zdeep - P["sea_shelf_d"]) * smoothstep(sw, sw + 220.0, d)
            + P["sea_rock_d"] * rock * (1.0 - X.exp(-d / 50.0)))
    # reef: beach toe, flat, crest, drop-off, fore-reef slope
    fw = P["reef_front_w"]
    z_r = (0.15 + (zf - 0.15) * smoothstep(0.0, 50.0, d) - 0.5 * (zf - 0.25) * smoothstep(W - 60.0, W - 10.0, d)
           + (zd - 0.5 * (zf + 0.25)) * smoothstep(W - 10.0, W + fw, d)
           + (zdeep - zd) * smoothstep(W + fw, W + fw + 450.0, d))
    depth = Rw * z_r + (1.0 - Rw) * z_nr
    del z_r, z_nr, W, zf, zd, sw
    # harbours: deep close to the shore
    depth = X.maximum(depth, harb * P["isl_harbour_depth"] * (1.0 - X.exp(-d / 70.0)))
    depth += 10.0 * smoothstep(1500.0, 4000.0, d)       # open water far out
    # smooth the composite floor over ~40 m (sea cells only)
    ocf = oc.astype(np.float64)
    depth = xp.gaussian_filter(depth * ocf, 10.0) / X.maximum(xp.gaussian_filter(ocf, 10.0), 1e-6)
    out = X.where(oc, -depth, hd)
    return xp.host(out), xp.host(Rw)


def fill_sea_pits(h, ocean, keep=None):
    """No closed pits in the sea floor: depressions (blue holes, moats)
    are filled up to their sill from the open sea at the map edges, with a
    faint slope. `keep`: cells left as they are (an intended deep)."""
    ny, nx = h.shape
    edge = np.zeros(h.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    z = np.where(ocean, h, np.maximum(h, 1.0)).astype(np.float64)
    hf, _, _ = priority_flood(z.ravel(), (edge & ocean).ravel(), ny, nx, 1e-5)
    hf = hf.reshape(h.shape)
    m = ocean if keep is None else ocean & ~keep
    return np.where(m, np.minimum(hf, -0.15), h)


def plain_texture(h, ocean, fpw, nc, seed, P):
    """Low relief on the plains at 4 m, all under ~2.5 % slope: beach-ridge
    stripes parallel to the shore near the sea (strand plains: ridges and
    swales beach_ridge_h high, ~beach_ridge_l apart, their spacing and
    strength wandering along the coast) and a faint undulation further
    inland. Only where the plain weight fpw is high and the land low."""
    from .pipeline import resample
    n = h.shape[0]
    rng = _rng(seed, 0xBE4)
    dxc = PX_FINE * UPSAMPLE
    n1 = spectral_noise(nc, rng, beta=3.0, lmax=2500 / dxc, lmin=500 / dxc, pad=1.3)
    n2 = spectral_noise(nc, rng, beta=3.0, lmax=3000 / dxc, lmin=800 / dxc, pad=1.3)
    n3 = spectral_noise(nc, rng, beta=2.6, lmax=900 / dxc, lmin=200 / dxc, pad=1.3)
    f1, f2, f3 = resample(n, [(n1, 1), (n2, 1), (n3, 1)])
    d = ndimage.distance_transform_edt(~ocean) * PX_FINE
    lam = P["beach_ridge_l"] * (1.0 + 0.25 * f1)
    phase = 2.0 * math.pi * d / lam + 1.5 * f2
    near = smoothstep(40.0, 140.0, d) * (1.0 - smoothstep(500.0, 1100.0, d + 300.0 * f2))
    amp = P["beach_ridge_h"] * near * smoothstep(-0.8, 0.4, f2)
    w = smoothstep(0.6, 0.95, fpw) * ((h < 30.0) & ~ocean)
    tex = amp * np.sin(phase) + P["plain_swell_h"] * f3 * smoothstep(200.0, 800.0, d)
    out = np.where(w > 0, h + w * tex, h)
    return np.where(ocean, h, np.maximum(out, np.minimum(h, 0.4)))


@xp.stage
def beach_faces(h, ocean, P):
    """Low land near the sea (below beach_h) is lowered onto a beach face
    rising beach_slope from 0.25 m at the waterline; higher shores (cliffs,
    headlands) are left alone."""
    X = xp.np
    hd = xp.dev(h)
    oc = xp.dev(ocean)
    d = xp.edt(~oc) * PX_FINE
    ramp = 0.25 + P["beach_slope"] * d
    low = (~oc) & (hd < P["beach_h"])
    return xp.host(X.where(low, X.minimum(hd, X.maximum(ramp, X.minimum(hd, 0.25))), hd))


def _coarse_noise(nc, rng, lmax, lmin):
    dxc = PX_FINE * UPSAMPLE
    return spectral_noise(nc, rng, beta=2.5, lmax=lmax / dxc, lmin=lmin / dxc, pad=1.3)


def _sink_specks(h, ocean, max_h=1.0, max_area=5e4):
    """Land specks lower than max_h and smaller than max_area (m^2) are
    sunk to a shallow sea floor."""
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


def islets_mask(h, ocean, exclude, max_h):
    """Islands layer: land of the small, low islands only (the import
    rescales heights under the mask by their maximum, so one tall island
    would thin the trees on all of them)."""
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


def karst_bay(ocean, vfoot, sites, shel, px, P):
    """Zone (0-1, 4 m) of the karst islets: a disc of isl_karst_r in the most
    sheltered water 300-1300 m from shore, away from the harbours, the
    volcano and the map edges; None if there is no such bay. Also returns
    the centre (x, y in m)."""
    s = 4
    n = ocean.shape[0]
    pc = px * s
    oc16 = ocean[::s, ::s]
    d16 = ndimage.distance_transform_edt(oc16) * pc
    yy, xx = np.mgrid[0:oc16.shape[0], 0:oc16.shape[1]] * pc
    far = np.ones(oc16.shape, bool)
    for x, y in sites:
        far &= np.hypot(xx - x * px, yy - y * px) > 1500.0
    vnear = ndimage.binary_dilation(vfoot[::s, ::s], iterations=int(1200.0 / pc))
    side = (n - 1) * px
    edge = np.minimum(np.minimum(xx, side - xx), np.minimum(yy, side - yy))
    sc = np.where(oc16 & far & ~vnear & (d16 > 300.0) & (d16 < 1300.0) & (edge > 1500.0), shel, 0.0)
    sc = ndimage.gaussian_filter(sc, 6.0)
    if sc.max() < 0.2:
        return None, None
    j = int(np.argmax(sc))
    ky, kx = divmod(j, oc16.shape[1])
    zc = (oc16 & (np.hypot(yy - ky * pc, xx - kx * pc) < P["isl_karst_r"]) & (d16 > 150.0)
          & (edge > 700.0)).astype(np.float32)
    z16 = ndimage.gaussian_filter(zc, 3.0)
    f = ndimage.zoom(z16, s, order=1, grid_mode=True, mode='nearest')[:n, :n]
    f = np.pad(f, ((0, n - f.shape[0]), (0, n - f.shape[1])), mode='edge')
    return np.clip(f, 0.0, 1.0).astype(np.float32), (kx * pc, ky * pc)


# ---------------------------------------------------------------- sea karst and coral cays

def hong_island(h, ocean, cx, cy, rng, P, room=1e9):
    """A limestone island with an enclosed lagoon (a 'hong': Koh Hong, El
    Nido's Big Lagoon): an irregular massif of karst pinnacles rising
    sheer from the water (walls up to karst_wall_deg, crest isl_hong_h_*),
    with a shallow lagoon off-centre inside it that opens to the sea
    through one narrow, slightly winding gap on the island's thin side.
    cx, cy: centre (m); room: largest radius (m). Returns heights and the
    island's footprint."""
    n = h.shape[0]
    px = PX_FINE
    R = min(rng.uniform(2.0 * P["isl_hong_r_min"], 2.0 * P["isl_hong_r_max"]), room)
    W = R * 1.6 + 40.0
    y0, y1 = max(0, int((cy - W) / px)), min(n, int((cy + W) / px) + 1)
    x0, x1 = max(0, int((cx - W) / px)), min(n, int((cx + W) / px) + 1)
    ny, nx = y1 - y0, x1 - x0
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64) * px
    X -= cx
    Y -= cy
    r = np.hypot(X, Y)
    th = np.arctan2(Y, X)
    k = max(ny, nx)

    def harm(amp, kmax):
        f = np.zeros_like(th)
        for kk in range(2, kmax):
            f += rng.normal(0, amp / kk ** 0.5) * np.cos(kk * th + rng.uniform(0, 2 * math.pi))
        return f

    nz = spectral_noise(k, rng, beta=2.5, lmax=400 / px, lmin=60 / px)[:ny, :nx]
    hr = harm(0.2, 8)
    island = ndimage.binary_fill_holes(r / (R * (1.0 + hr)) + 0.08 * nz < 1.0)
    # the lagoon, off-centre towards the island's thin side
    tl = rng.uniform(-math.pi, math.pi)
    off = rng.uniform(0.25, 0.4) * R
    lx, ly = off * math.cos(tl), off * math.sin(tl)
    Rl = rng.uniform(0.28, 0.4) * R
    rl = np.hypot(X - lx, Y - ly)
    thl = np.arctan2(Y - ly, X - lx)
    hl = np.zeros_like(thl)
    for kk in range(2, 6):
        hl += rng.normal(0, 0.12 / kk ** 0.5) * np.cos(kk * thl + rng.uniform(0, 2 * math.pi))
    lagoon = (rl < Rl * (1.0 + hl)) & island
    lagoon &= ndimage.binary_erosion(island, iterations=int(50.0 / px))      # keep a wall round it
    # the gap: from the lagoon out through the thin side, slightly winding
    gw = rng.uniform(P["isl_hong_gap_min"], P["isl_hong_gap_max"])
    tt = np.linspace(0.0, 1.0, 120)
    bend = rng.uniform(-0.25, 0.25)
    ang = tl + bend * np.sin(np.pi * tt)
    rr = tt * (R * 1.5)
    gx_, gy_ = lx + rr * np.cos(ang), ly + rr * np.sin(ang)
    dg = np.full(X.shape, np.inf)
    for qx, qy in zip(gx_, gy_):
        dg = np.minimum(dg, np.hypot(X - qx, Y - qy))
    gap = (dg < gw / 2.0) & island & ~lagoon
    rock = island & ~lagoon & ~gap
    # a sandy terrace on the side away from the gap (a beach and room for a
    # village or a resort, as on El Nido's islands)
    tt_ = tl + math.pi + rng.uniform(-0.6, 0.6)
    wt = P["isl_hong_terrace"] * np.maximum(np.cos((th - tt_ + math.pi) % (2 * math.pi) - math.pi), 0.0) ** 2
    r_ext = R * (1.0 + hr) + wt
    terrace = (r < r_ext) & ~island & (wt > 20.0)
    # the massif: a base level with pinnacles, sheer walls from every water edge
    H = rng.uniform(P["isl_hong_h_min"], P["isl_hong_h_max"])
    top = 0.5 * H * (1.0 + 0.25 * spectral_noise(k, rng, beta=2.5, lmax=300 / px, lmin=50 / px)[:ny, :nx])
    ys, xs = np.nonzero(rock)
    for i in range(int(rng.integers(10, 22))):
        j = int(rng.integers(ys.size))
        pyx, pxx = ys[j], xs[j]
        hp = H * rng.uniform(0.6, 1.0)
        rp = rng.uniform(40.0, 110.0)
        dd = np.hypot(Y - Y[pyx, pxx], X - X[pyx, pxx])
        top = np.maximum(top, hp * np.clip(1.0 - dd / rp, 0.0, 1.0) ** 1.2)
    d_wall = ndimage.distance_transform_edt(rock) * px
    sw = math.tan(math.radians(P.get("karst_wall_deg", KARST_DEFAULTS["karst_wall_deg"])))
    z = np.minimum(top, sw * d_wall) + 2.0 * nz * np.clip(d_wall / 20.0, 0.0, 1.0)
    win = h[y0:y1, x0:x1]
    floor = -rng.uniform(1.5, 3.0)
    out = np.where(rock, np.maximum(win, z), win)
    out = np.where(terrace, 0.9 + 0.012 * np.maximum(r_ext - r, 0.0), out)
    out = np.where(lagoon, floor, out)                  # hong lagoons are shallow
    out = np.where(gap, np.maximum(np.minimum(win, floor - 0.5), floor - 2.5), out)
    hn = h.copy()
    hn[y0:y1, x0:x1] = out
    foot = np.zeros(h.shape, bool)
    foot[y0:y1, x0:x1] = island | terrace
    return hn, foot


def coral_cays(h, ocean, rng, P):
    """Coral cays (isl_cays of them): low sand islands on shallow reef
    platforms out in open water, far from the islands. Returns heights and
    the cays' sites (x, y in m)."""
    n = h.shape[0]
    px = PX_FINE
    s = 8
    oc = ocean[::s, ::s]
    d = ndimage.distance_transform_edt(oc) * px * s
    side = (n - 1) * px
    yy, xx = np.mgrid[0:oc.shape[0], 0:oc.shape[1]] * px * s
    edge = np.minimum(np.minimum(xx, side - xx), np.minimum(yy, side - yy))
    ok = oc & (d > P["isl_cay_d_min"]) & (d < P["isl_cay_d_max"]) & (edge > 1300.0)
    sites = []
    for i in range(int(P["isl_cays"])):
        cand = np.flatnonzero(ok.ravel())
        if cand.size == 0:
            break
        j = cand[rng.integers(cand.size)]
        cy, cx = divmod(j, oc.shape[1])
        cxm, cym = cx * px * s, cy * px * s
        sites.append((cxm, cym))
        ok &= np.hypot(xx - cxm, yy - cym) > 2500.0
        # the reef platform: shallow, with a steep reef wall round it
        a, b = rng.uniform(300.0, 800.0), rng.uniform(180.0, 450.0)
        ang = rng.uniform(0, math.pi)
        R = a + 150.0
        y0, y1 = max(0, int((cym - R) / px)), min(n, int((cym + R) / px) + 1)
        x0, x1 = max(0, int((cxm - R) / px)), min(n, int((cxm + R) / px) + 1)
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64) * px
        X -= cxm
        Y -= cym
        u = (X * math.cos(ang) + Y * math.sin(ang))
        v = (-X * math.sin(ang) + Y * math.cos(ang))
        th = np.arctan2(v, u)
        wob = 1.0 + 0.1 * np.cos(3 * th + rng.uniform(0, 6.3)) + 0.06 * np.cos(5 * th + rng.uniform(0, 6.3))
        e = np.hypot(u / a, v / b) / wob
        win = h[y0:y1, x0:x1]
        plat = -(0.5 + 1.0 * smoothstep(0.0, 0.8, e))
        wplat = smoothstep(1.15, 0.95, e)
        out = np.where(wplat > 0, np.maximum(win, win + wplat * (plat - win)), win)
        # the cay at the leeward end
        ca, cb = rng.uniform(70.0, 260.0), rng.uniform(40.0, 130.0)
        off = rng.uniform(0.2, 0.45) * a * (1 if rng.random() < 0.5 else -1)
        thc = np.arctan2(v / cb, (u - off) / ca)
        wob_c = 1.0 + 0.12 * np.cos(2 * thc + rng.uniform(0, 6.3)) + 0.08 * np.cos(3 * thc + rng.uniform(0, 6.3))
        ec = np.hypot((u - off) / ca, v / cb) / wob_c
        hc_ = rng.uniform(1.4, 3.0)
        cay = hc_ * np.clip(1.0 - ec ** 2, 0.0, 1.0) ** 0.6 - 0.4 * smoothstep(1.0, 1.4, ec)
        out = np.where(ec < 1.4, np.maximum(out, cay), out)
        hn = h.copy()
        hn[y0:y1, x0:x1] = out
        h = hn
    return h, sites


# ---------------------------------------------------------------- the dividing ridge

def _axial(shape, main, dx):
    """Coordinate along the main island's axis (m from its centre)."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    return (xx * dx - main["cx"]) * math.cos(main["phi"]) + (yy * dx - main["cy"]) * math.sin(main["phi"])


def _crest(h, a, band, binw):
    """Highest height per bin of width binw (m) along `a` within `band`:
    (bin starts, crest heights; -inf where the band is empty)."""
    a0 = float(a[band].min())
    idx = ((a - a0) / binw).astype(np.int64)
    nb = int(idx[band].max()) + 1
    c = np.full(nb, -np.inf)
    np.maximum.at(c, idx[band], h[band])
    return a0 + binw * np.arange(nb), c, idx


def alluvial_fill(hc, ocean_c, zones, dxc, P, seed, boost=None):
    """Coastal and valley plains as an alluvial fill: a smooth surface that
    rises inland from the shore (fill_plain_grad, varying along the coast,
    half as steep on the windward side, raised by fill_low_boost in the
    lowland basins and the ridge's end gap, with a faint undulation) fills
    every hollow below it; the hills stand out of it. So the plains' edges
    follow the contours, with spurs running out into the plain and floors
    tapering up the valleys, and low hills stay as knolls. Above the
    surface a concave footslope (fill_foot_h high) blends the hillsides into
    the plain. `boost` (m, optional): extra fill. Returns the heights and
    the plain weight (1 on the fill, fading over the footslope)."""
    nc = hc.shape[0]
    rng = _rng(seed, 0xF11)
    land = ~ocean_c
    # the inland rise follows the drainage: distance to the sea along the
    # flow paths (smoothed), so a basin's fill grades down through its
    # outlet and never stands above the plain it drains to
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), nc, nc, 1e-4)
    rcv, dr, _ = flow_routing(hf, ocean_c.ravel(), order, nc, nc, dxc)
    d = _flow_length(order, rcv, dr, ocean_c.ravel()).reshape(hc.shape)
    d = ndimage.gaussian_filter(np.minimum(d, 6000.0), 2.0)
    d = np.where(land, np.maximum(d, ndimage.distance_transform_edt(land) * dxc), 0.0)
    big = spectral_noise(nc, rng, beta=3.0, lmax=6000 / dxc, lmin=1500 / dxc, pad=1.3)
    und = spectral_noise(nc, rng, beta=3.0, lmax=1500 / dxc, lmin=300 / dxc, pad=1.3)
    sig = zones["main"]["sig"]
    windward = smoothstep(-200.0, 400.0, sig * zones["d_sp"]) * zones["main_land"]
    g = P["fill_plain_grad"] * np.clip(1.0 + 0.5 * big, 0.25, 1.9) * (1.0 - 0.5 * windward)
    # broad: the boost must not tilt the plain where the lowland ends
    low = smoothstep(0.25, 0.75, ndimage.gaussian_filter(zones["low"], 12.0))
    # the boosts fade in from the shore: plains meet the sea at beach level
    inland = smoothstep(150.0, 1500.0, d)
    fill = (P["infill_z0"] + g * np.minimum(d, 4000.0) + P["fill_low_boost"] * low * inland
            + P["basin_undulation"] * und * smoothstep(100.0, 500.0, d))
    if boost is not None:
        fill = fill + boost * smoothstep(100.0, 700.0, d)
    ex = hc - fill
    # colluvial apron: the plain rises gently (concave) towards the hills
    hill = land & (ex > 3.0)
    d_h = ndimage.distance_transform_edt(~hill) * dxc
    fill = fill + P["fill_apron_h"] * np.exp(-d_h / P["fill_apron_l"]) * smoothstep(0.0, 200.0, d)
    # the plain itself: relaxed towards a harmonic surface between the shore
    # (beach level) and the hill feet, so it has no roof-ridge creases where
    # distances from two shores meet
    fill = _relax_plain(hc, ocean_c, fill, P)
    # alluvial fans where valleys open onto the plain
    fill = fill + _fans(hc, ocean_c, fill, dxc, P)
    ex = hc - fill
    t = np.clip(ex / P["fill_foot_h"], 0.0, 1.0)
    s = t * t * (3.0 - 2.0 * t)
    out = np.where(ex < 0.0, fill, fill + ex * s)
    # hill remnants thinner than ~100 m (spur tips, walls left standing in
    # the plain) are worn down to low ridges
    hillm = land & (ex > 2.0)
    thin = hillm & ~ndimage.binary_dilation(ndimage.binary_erosion(hillm, iterations=3), iterations=4)
    out = np.where(thin, fill + np.minimum(ex, 12.0) * s, out)
    # a few low knolls (inselbergs) stand out of the broad plains
    out = np.maximum(out, _knolls(out, ex < 0.0, d, d_h, zones, dxc, P, seed))
    out = np.where(land, out, hc)
    # closed hollows (a basin behind a narrow outlet) fill with a gentle
    # slope towards their outlet, never as a dead-flat pond
    of, _, _ = priority_flood(np.ascontiguousarray(out).ravel(), ocean_c.ravel(), nc, nc, P["fill_pond_grad"] * dxc)
    out = np.where(land, of.reshape(out.shape), out)
    # knolls get gullies like any hill; the plain itself none
    w = np.where(land, np.where(out > fill + 2.0, np.minimum(1.0 - s, 0.3), 1.0 - s), 0.0)
    return out, w


@njit(cache=True)
def _flow_length(order, rcv, dr, ocean):
    """Distance (m) from each cell to the sea along its drainage path."""
    n = order.size
    L = np.zeros(n)
    for j in range(n):
        c = order[j]
        r = rcv[c]
        if ocean[c] or r == c:
            L[c] = 0.0
        else:
            L[c] = L[r] + dr[c]
    return L


def _relax_plain(hc, ocean_c, fill, P):
    """Relax the fill surface on the plain (where it buries the terrain)
    towards a harmonic surface whose boundary values are the beach level
    at the shore and the fill (at most 3 m above it) at the hill feet."""
    plain = (hc < fill) & ~ocean_c
    b = np.where(plain, fill, np.where(ocean_c, P["infill_z0"], np.minimum(hc, fill + 3.0)))
    b = np.ascontiguousarray(b, dtype=np.float64)
    coef = np.where(plain, 0.24, 0.0)
    diffuse(b, ~plain, coef, int(P["fill_relax_n"]))
    return np.where(plain, b, fill)


def _fans(hc, ocean_c, fill, dxc, P):
    """Alluvial fans: low cones (fan_h + fan_hk sqrt(A km^2) high, fan_r +
    fan_rk sqrt(A km^2) in radius) on the plain where a valley draining A
    leaves the hills, built on the local plain surface so they blend into
    it. Returns the height added (0 where no fan)."""
    ny, nx = hc.shape
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), ny, nx, 1e-4)
    rcv, _, A = flow_routing(hf, ocean_c.ravel(), order, ny, nx, dxc)
    plain = (hc <= fill + 1.0) & ~ocean_c
    pf = plain.ravel()
    cand = np.flatnonzero(~pf & ~ocean_c.ravel() & pf[rcv] & (A >= P["fan_a_min"]))
    out = np.zeros(hc.shape)
    if cand.size == 0:
        return out
    cand = cand[np.argsort(-A[cand])][:400]
    done = np.zeros(hc.shape, bool)
    for c in cand:
        y, x = divmod(int(c), nx)
        if done[y, x]:
            continue
        sa = math.sqrt(A[c] / 1e6)
        H = min(P["fan_h"] + P["fan_hk"] * sa, 14.0)
        R = min(P["fan_r"] + P["fan_rk"] * sa, 550.0)
        r = int(R / dxc) + 1
        y0, y1, x0, x1 = max(0, y - r), min(ny, y + r + 1), max(0, x - r), min(nx, x + r + 1)
        Y, X = np.mgrid[y0:y1, x0:x1]
        dd = np.hypot(Y - y, X - x) * dxc
        z = H * np.clip(1.0 - dd / R, 0.0, 1.0) ** 2.0
        win = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = np.where(plain[y0:y1, x0:x1], np.maximum(win, z), win)
        done[y0:y1, x0:x1] |= dd < 0.4 * R
    return out


def _knolls(h, plain, d_sea, d_hill, zones, dxc, P, seed):
    """Low rounded hills (inselbergs) scattered on the broad plains, away
    from the hills, the shore and the ridge's way round. Returns a height
    field (-inf where none)."""
    rng = _rng(seed, 0xC0A)
    ny, nx = h.shape
    ok = plain & (d_hill > 450.0) & (d_sea > 350.0) & (zones["endlow"] < 0.2)
    out = np.full(h.shape, -np.inf)
    n = int(rng.poisson(ok.sum() * dxc * dxc / 1e6 * P["knoll_density"]))
    cells = np.flatnonzero(ok.ravel())
    if n == 0 or cells.size == 0:
        return out
    placed = []
    for c in rng.choice(cells, size=min(n * 3, cells.size), replace=False):
        if len(placed) >= n:
            break
        y, x = divmod(int(c), nx)
        if any(math.hypot(y - py, x - px_) * dxc < 900.0 for py, px_ in placed):
            continue
        placed.append((y, x))
        Hk = rng.uniform(P["knoll_h_min"], P["knoll_h_max"])
        R = max(Hk / rng.uniform(0.1, 0.16), 160.0)     # broad and rounded, 6-9 deg flanks
        el, ang = rng.uniform(1.0, 1.4), rng.uniform(0, math.pi)
        r = int(R * el / dxc) + 2
        y0, y1, x0, x1 = max(0, y - r), min(ny, y + r + 1), max(0, x - r), min(nx, x + r + 1)
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        u = ((X - x) * math.cos(ang) + (Y - y) * math.sin(ang)) * dxc
        v = (-(X - x) * math.sin(ang) + (Y - y) * math.cos(ang)) * dxc
        e = np.hypot(u / (R * el), v / R)
        z = h[y, x] + Hk * np.clip(1.0 - e * e, 0.0, 1.0) ** 1.5
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], z)
    return out


def _route_round_ok(hc, ocean_c, zones, dxc, width):
    """Is there a strip of land at least `width` wide and under 8 % grade
    joining the lowlands of the ridge's two sides? (coarse grid)"""
    land = ~ocean_c
    lab, n = ndimage.label(land, structure=np.ones((3, 3)))
    if n == 0:
        return False
    main = lab == int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
    gy, gx = np.gradient(ndimage.gaussian_filter(hc, 1.0), dxc)
    flat = main & (np.hypot(gx, gy) < 0.07)                    # a margin for the 4 m detail
    d_sp = zones["d_sp"]
    A = main & (d_sp > 400.0) & (hc < 80.0)
    B = main & (d_sp < -400.0) & (hc < 80.0)
    core = ndimage.distance_transform_edt(flat) * dxc > width / 2.0
    return _connects(core, A, B)


def _route_corridor(hc, ocean_c, zones, dxc, P):
    """Lower a corridor (route_round_w wide, gentle sides) along the
    cheapest low path between the lowlands of the ridge's two sides that
    stays off the high crest, so the way round exists. Only lowers.
    Returns the heights and the corridor's weight (0-1)."""
    land = ~ocean_c
    lab, n = ndimage.label(land, structure=np.ones((3, 3)))
    main = lab == int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
    d_sp = zones["d_sp"]
    A = main & (d_sp > 400.0) & (hc < 80.0)
    B = main & (d_sp < -400.0) & (hc < 80.0)
    if not A.any() or not B.any():
        return hc, np.zeros(hc.shape)
    # keep off the crest (only ground below its foot) and off the shore
    # (the corridor's full width must be land)
    d_sea = ndimage.distance_transform_edt(main) * dxc
    trav = main & (hc < np.percentile(hc[main], 70)) & (d_sea > 0.5 * P["route_round_w"] + 150.0)
    src = np.flatnonzero((A & trav).ravel()).astype(np.int64)
    g = sea_geodesic(trav, np.maximum(hc, 0.0), src, dxc, 8.0)
    gb = np.where(B & trav, g, np.inf)
    k = int(np.argmin(gb))
    if not np.isfinite(gb.flat[k]):
        return hc, np.zeros(hc.shape)
    ny, nx = hc.shape
    py, px_ = divmod(k, nx)
    path = [(py, px_)]
    for _ in range(4 * ny):
        best = (g[py, px_], py, px_)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                qy, qx = py + dy, px_ + dx
                if 0 <= qy < ny and 0 <= qx < nx and g[qy, qx] < best[0]:
                    best = (g[qy, qx], qy, qx)
        if best[1:] == (py, px_):
            break
        py, px_ = best[1], best[2]
        path.append((py, px_))
    path = np.array(path)
    zp = ndimage.gaussian_filter1d(ndimage.minimum_filter1d(hc[path[:, 0], path[:, 1]], 9), 3.0)
    # graded: at most 5 % along the path (a lower envelope)
    ds = np.hypot(*np.diff(path, axis=0).T) * dxc
    for i in range(1, zp.size):
        zp[i] = min(zp[i], zp[i - 1] + 0.05 * ds[i - 1])
    for i in range(zp.size - 2, -1, -1):
        zp[i] = min(zp[i], zp[i + 1] + 0.05 * ds[i])
    on = np.ones(hc.shape, bool)
    on[path[:, 0], path[:, 1]] = False
    dist, (iy, ix) = ndimage.distance_transform_edt(on, return_indices=True)
    dist *= dxc
    zmap = np.full(hc.shape, np.inf)
    zmap[path[:, 0], path[:, 1]] = zp
    half = 0.5 * P["route_round_w"] + 120.0
    zc = zmap[iy, ix] + 0.25 * np.maximum(dist - half, 0.0)
    return (np.where(main & (dist < half + 400.0), np.minimum(hc, zc), hc),
            np.where(main, smoothstep(half + 150.0, half, dist), 0.0))


def ensure_route_round(hc0, ocean_c, zones, dxc, P, seed, w):
    """The way round the ridge must exist: if no gentle strip (< 8 %,
    route_round_w wide) joins the two sides, the alluvial fill in the open
    end's gap and along the windward strip there is raised step by step
    (route_boost m each) until one does. hc0: heights before the fill.
    Returns heights, plain weight and the number of steps."""
    hc, _ = alluvial_fill(hc0, ocean_c, zones, dxc, P, seed)
    band = ndimage.gaussian_filter(zones["endlow"], 8.0)             # broad: no tilted steps
    for k in range(4):
        if _route_round_ok(hc, ocean_c, zones, dxc, P["route_round_w"] + 150.0):
            return hc, w, k
        hc, w = alluvial_fill(hc0, ocean_c, zones, dxc, P, seed, boost=(k + 1) * P["route_boost"] * band)
    if _route_round_ok(hc, ocean_c, zones, dxc, P["route_round_w"] + 150.0):
        return hc, w, 4
    # last resort: a low col along the cheapest low path round the open
    # end(s), lowered to that path's smoothed floor with gentle sides
    hc, corr = _route_corridor(hc, ocean_c, zones, dxc, P)
    # the corridor is a plain too: no gullies cut across it at 4 m
    return hc, np.maximum(w, corr), 5


def ensure_ridge(hc, ocean_c, zones, P, dxc):
    """Keep the dividing ridge a barrier: along its span (between the open
    ends' drops) every 100 m cross-section of the crest zone reaches
    ridge_crest_min, the designed passes ridge_pass_min. Where the evolved
    crest falls short (valley heads from both sides can meet in a deep
    saddle) the relief round the ridge line is scaled up there: heights
    times a factor that varies smoothly along the ridge (interpolated, not
    per bin) and fades across it, so valleys and plains rise little and
    nothing straight is stamped on the land. Returns the heights and the
    largest factor."""
    main = zones["main"]
    rd = zones["ridge"]
    a = _axial(hc.shape, main, dxc)
    d_sp = zones["d_sp"]
    land = ~ocean_c & zones["main_land"]
    band = land & (np.abs(d_sp) < 1200.0)
    if not band.any():
        return hc, 1.0
    a_bins, c, _ = _crest(hc, a, band, 100.0)
    La = main["La"]
    lo, hi = -(rd["lo_end"] + 0.03) * La, (rd["hi_end"] + 0.03) * La
    tgt = np.full(c.shape, P["ridge_crest_min"])
    for ap in rd["passes"]:
        near = np.abs(a_bins + 50.0 - ap * La) < 0.8 * P["ridge_pass_w"]
        tgt[near] = P["ridge_pass_min"]
    inside = (a_bins + 50.0 > lo) & (a_bins + 50.0 < hi) & np.isfinite(c)
    k = np.where(inside, np.clip(1.08 * tgt / np.maximum(c, 50.0), 1.0, 2.2), 1.0)
    if k.max() <= 1.0:
        return hc, 1.0
    k = ndimage.maximum_filter1d(k, 5)                  # reach ~200 m either side of a low bin ...
    k = ndimage.gaussian_filter1d(k, 3.0)              # ... and taper smoothly along the ridge
    kk = np.interp(a, a_bins + 50.0, k)
    w = np.exp(-(d_sp / P["ridge_bump_w"]) ** 2)
    return np.where(land, hc * (1.0 + (kk - 1.0) * w), hc), float(k.max())


def pass_valleys(hc, ocean_c, zones, dxc, P):
    """The designed passes get approach valleys a winding road can climb:
    from each pass's saddle the valley on either side (followed down its
    drainage, the path smoothed) is aggraded to a steady grade from the
    saddle to the valley mouth; its floor fills the bottom of the valley
    (colluvium) up to that grade, connected to the path, with a concave
    footslope into the valley sides. Only raises. Returns the heights and
    the approaches' grades (m/m)."""
    rd = zones["ridge"]
    if not rd["passes"]:
        return hc, []
    main = zones["main"]
    La = main["La"]
    ny, nx = hc.shape
    a = _axial(hc.shape, main, dxc)
    d_sp = zones["d_sp"]
    land = ~ocean_c
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), ny, nx, 1e-4)
    rcv, _, _ = flow_routing(hf, ocean_c.ravel(), order, ny, nx, dxc)
    grades = []
    out = hc.copy()
    for ap in rd["passes"]:
        sel = land & (np.abs(a - ap * La) < 450.0) & (np.abs(d_sp) < 1500.0)
        if not sel.any():
            continue
        ab, c, idx = _crest(hc, a, sel, 60.0)
        ok = np.isfinite(c)
        if not ok.any():
            continue
        jb = int(np.argmin(np.where(ok, c, np.inf)))
        cells = np.flatnonzero((sel & (idx == jb)).ravel())
        sc = cells[int(np.argmax(hc.ravel()[cells]))]
        sy, sx = divmod(int(sc), nx)
        zs = float(hc[sy, sx])
        for side in (1.0, -1.0):
            r = int(250.0 / dxc)
            y0, y1, x0, x1 = max(0, sy - r), min(ny, sy + r + 1), max(0, sx - r), min(nx, sx + r + 1)
            cand = land[y0:y1, x0:x1] & (side * (d_sp[y0:y1, x0:x1] - d_sp[sy, sx]) > 2.0 * dxc)
            if not cand.any():
                continue
            # of the valleys heading near the saddle, the longest (the gentlest way up)
            path = None
            for k in np.flatnonzero(cand.ravel())[::3]:
                py, px_ = divmod(int(k), x1 - x0)
                cur = (py + y0) * nx + px_ + x0
                pth = [sc, cur]
                for _ in range(800):
                    nxt = int(rcv[cur])
                    if nxt == cur or ocean_c.ravel()[nxt] or hc.ravel()[nxt] < P["pass_mouth_h"]:
                        break
                    pth.append(nxt)
                    cur = nxt
                if path is None or len(pth) > len(path):
                    path = pth
            if path is None or len(path) < 8:
                continue
            py_, px2 = np.divmod(np.array(path), nx)
            py_ = ndimage.gaussian_filter1d(py_.astype(np.float64), 3.0, mode="nearest")
            px2 = ndimage.gaussian_filter1d(px2.astype(np.float64), 3.0, mode="nearest")
            ds = np.hypot(np.diff(py_), np.diff(px2)) * dxc
            S = np.concatenate([[0.0], np.cumsum(ds)])
            ze = float(hc.ravel()[path[-1]])
            zf = zs - (zs - ze) * S / max(S[-1], 1.0)
            grades.append((zs - ze) / max(S[-1], 1.0))
            iy = np.clip(np.round(py_).astype(int), 0, ny - 1)
            ix = np.clip(np.round(px2).astype(int), 0, nx - 1)
            mark = np.ones(hc.shape, bool)
            mark[iy, ix] = False
            zmap = np.full(hc.shape, np.nan)
            zmap[iy, ix] = zf
            dist, (jy, jx) = ndimage.distance_transform_edt(mark, return_indices=True)
            zt = zmap[jy, jx]
            near = (dist * dxc < P["pass_valley_w"]) & land
            below = near & (out < zt)
            lab, nl = ndimage.label(below)
            keep = np.unique(lab[iy, ix])
            fillm = np.isin(lab, keep[keep > 0])
            out = np.where(fillm, zt, out)
            # concave footslope into the valley sides
            ex = out - zt
            foot = near & ~fillm & (ex > 0) & (ex < 20.0) & ndimage.binary_dilation(fillm, iterations=6)
            t = np.clip(ex / 20.0, 0.0, 1.0)
            out = np.where(foot, zt + ex * t * t * (3.0 - 2.0 * t), out)
    return out, grades


def _connects(mask, A, B):
    """True if a connected component of `mask` (8-connected) holds cells of both A and B."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return False
    la = np.unique(lab[A & mask])
    lb = np.unique(lab[B & mask])
    return bool(np.intersect1d(la[la > 0], lb[lb > 0]).size)


def ridge_report(h, ocean, zones, P):
    """How the main island's ridge divides it, on a 16 m grid: crest length
    (cross-sections whose highest point is >= 350 m) over the island's
    length, the lowest saddle (the lowest cross-section top along the high
    crest, 600 m in from its ends), the way round (a strip of land under
    8 % grade joining the lowlands of the two sides; its width), land
    < 3 % slope on each side, and the other islands (area, flat share,
    top)."""
    s = UPSAMPLE
    px = PX_FINE * s
    gy, gx = np.gradient(h, PX_FINE)
    slope = np.hypot(gx, gy)[::s, ::s]
    del gy, gx
    h16 = h[::s, ::s]
    # road grade: over ~16 m
    gy, gx = np.gradient(ndimage.gaussian_filter(h, 2.0)[::s, ::s], px)
    grade = np.hypot(gx, gy)
    del gy, gx
    land = (h16 >= 0) & ~ocean[::s, ::s]
    lab, n = ndimage.label(land, structure=np.ones((3, 3)))
    if n == 0:
        return {}
    sizes = np.bincount(lab.ravel())[1:]
    mid = lab == int(np.argmax(sizes)) + 1
    main = zones["main"]
    a = _axial(h16.shape, main, px)
    d_sp = zones["d_sp"][:h16.shape[0], :h16.shape[1]]
    length = float(a[mid].max() - a[mid].min())
    band = mid & (np.abs(d_sp) < 1500.0)
    a_bins, c, _ = _crest(h16, a, band, 100.0)
    high = np.isfinite(c) & (c >= 350.0)
    out = {"island_length_km": round(length / 1000, 1),
           "crest_length_km": round(high.sum() * 0.1, 1),
           "crest_share": round(high.sum() * 100.0 / max(length, 1.0), 2),
           "crest_peak_m": round(float(c[np.isfinite(c)].max())),
           "passes_designed": len(zones["ridge"]["passes"]),
           "ends_open": [bool(e) for e in zones["ridge"]["ends"]]}
    A = mid & (d_sp > 400.0) & (h16 < 80.0)
    B = mid & (d_sp < -400.0) & (h16 < 80.0)
    if high.any() and A.any() and B.any():
        # the crest: the lowest cross-section top within the high crest's
        # extent, away from its ends (where the way round goes)
        a_lo, a_hi = a_bins[high].min() + 600.0, a_bins[high].max() + 100.0 - 600.0
        inner = np.isfinite(c) & (a_bins >= a_lo) & (a_bins + 100.0 <= a_hi)
        out["lowest_saddle_m"] = round(float(c[inner].min())) if inner.any() else None
        # the way round: a strip of gentle land (< 8 %) joining the sides
        flat = mid & (grade < 0.08)
        d_f = ndimage.distance_transform_edt(flat) * px
        width = 0.0
        for r in (8.0, 50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 600.0):
            core = d_f > r
            if _connects(core, A, B):
                width = 2.0 * r
            else:
                break
        out["route_round_width_m"] = round(width)
        out["route_round"] = width >= 300.0
    lowf = slope < 0.03
    sideA, sideB = mid & (d_sp > 0), mid & (d_sp <= 0)
    sg = main["sig"]
    out["flat_lt3pct_side"] = {("steep" if sg > 0 else "broad"): round(float(lowf[sideA].mean()), 3),
                               ("broad" if sg > 0 else "steep"): round(float(lowf[sideB].mean()), 3)}
    out["main_km2"] = round(float(mid.sum()) * px * px / 1e6, 1)
    others = []
    for i in np.argsort(-sizes):
        if i == int(np.argmax(sizes)):
            continue
        area = sizes[i] * px * px / 1e6
        if area < 0.3:
            break
        m = lab == i + 1
        fl, nf = ndimage.label(m & (slope < 0.05))
        big = int(np.bincount(fl.ravel())[1:].max()) if nf else 0
        others.append({"km2": round(area, 1), "flat_lt3pct": round(float(lowf[m].mean()), 3),
                       "largest_flat_ha": round(big * px * px / 1e4, 1),
                       "top_m": round(float(h16[m].max()))})
    out["other_islands"] = others
    return out


def generate(args, P, theme):
    """The islands theme: run the whole pipeline (see the module docstring);
    `args` carries seed, size, water, drops, out, debug, climate (and cpu)."""
    from .pipeline import (upsample, resample, raise_relief, valley_floors, fine_incision, land_floor,
                           finish_water, slope_cap, export, round_crests)
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n = args.size
    assert (n - 1) % UPSAMPLE == 0, "--size must be 4k+1 (e.g. 2049, 4097)"
    nc = (n - 1) // UPSAMPLE + 1
    dxc = PX_FINE * UPSAMPLE
    seed = int(args.seed)
    rng = np.random.default_rng(seed)
    log(f"seed {seed}: {n}x{n} px = {(n - 1) * PX_FINE / 1000:.1f} km; coarse grid {nc}x{nc} @ {dxc:.0f} m")
    cpu = getattr(args, "cpu", False)
    xp.prewarm(cpu)

    # 1. layout and 2. evolution graded to the paleo coast
    ocean_p, U, K, h0, zones = make_island_layout(nc, rng, dxc, P, args.water)
    v, pl = zones["volcano"], zones["plateau"]
    rd = zones["ridge"]
    log(f"layout: paleo land {(~ocean_p).mean() * 100:.0f}%, {len(zones['sats'])} other islands"
        + (f", plateau island r {pl['R'] / 1000:.1f} km" if pl else "")
        + (f"; volcano {'joined' if v['joined'] else 'separate'}, rim {v['H']:.0f} m, "
           f"coast radius {v['r_c'] / 1000:.1f} km" if v else "; no volcano")
        + f"; ridge ends {'open' if rd['ends'][0] else 'closed'}/{'open' if rd['ends'][1] else 'closed'}, "
          f"{len(rd['passes'])} pass(es)")
    s_c = zones["s_c"]
    n2 = min(P["steps_pinned"], P["steps"] - 1)
    hp, _, _, _ = evolve(h0, ocean_p, U, K, zones["kd"], P["G"], s_c, dxc, P["steps"] - n2, P["dt"], P["a_c"],
                         flow_random=P["flow_random"], seed=seed)
    if args.debug:
        Image.fromarray(colorize(np.where(ocean_p, -20.0, hp), dxc)).save(f"{args.out}_dbg0_paleo.png")

    # 3. sea-level rise (the volcano and plateau island to come count as
    # land) and infill, iterated to the target water share
    extra = np.zeros(ocean_p.shape, bool)
    if v:
        extra |= volcano_disc(ocean_p.shape, v, dxc)
    target = args.water
    for it in range(4):
        h2, oc2, rise = transgress_islands(hp, ocean_p, target, extra, P)
        hc, ocean_c, held = inlet_infill(h2, oc2, oc2 & ~ocean_p, zones["plain"], dxc, seed, P)
        share = float((ocean_c & ~extra).mean())
        if abs(share - args.water) < 0.004 or (rise <= P["slr_min"] + 1e-6 and share > args.water):
            break
        target += args.water - share
    log(f"sea-level rise {rise:.1f} m; infill {held.sum() * dxc ** 2 / 1e6:.1f} km^2; sea {share * 100:.0f}%")
    infill_km2 = float(held.sum()) * dxc ** 2 / 1e6
    if v:
        v, hc, ocean_c = place_volcano(v, hc, ocean_c, dxc, P)
        log(f"volcano at ({v['cx'] / 1000:.1f}, {v['cy'] / 1000:.1f}) km, gap to the island {v['gap']:.0f} m")

    # 4. evolution after the rise, the infill and the plateau held, the sea
    # floor held at 0; the relief raise; the ridge kept a barrier
    bathy = hc[ocean_c].copy()
    hc[ocean_c] = 0.0
    hc, A, rcv, order = evolve(hc, ocean_c, np.where(held, 0.0, U), K, zones["kd"], P["G"], s_c, dxc, n2,
                               P["dt"], P["a_c"], pinned=held, label="after the rise",
                               flow_random=P["flow_random"], seed=seed)
    hc[ocean_c] = np.minimum(bathy, -0.5)
    hc = raise_relief(hc, order, rcv, A, zones["mtn"], ocean_c | held, P)
    hc, lift = ensure_ridge(hc, ocean_c, zones, P, dxc)
    if lift > 1.0:
        log(f"ridge relief scaled by up to x{lift:.2f} where the crest was low")
    hc, pass_grades = pass_valleys(hc, ocean_c, zones, dxc, P)
    if pass_grades:
        log("pass approaches graded at " + ", ".join(f"{g * 100:.0f} %" for g in pass_grades))
    hc0 = hc
    hc, w_bp = alluvial_fill(hc0, ocean_c, zones, dxc, P, seed)
    hc, w_bp, n_boost = ensure_route_round(hc0, ocean_c, zones, dxc, P, seed, w_bp)
    log(f"alluvial plains: {(w_bp > 0.9).sum() * dxc ** 2 / 1e6:.1f} km^2"
        + (f" (end gap filled higher {n_boost}x for the way round)" if n_boost else ""))
    if args.debug:
        Image.fromarray(colorize(hc, dxc)).save(f"{args.out}_dbg1_evolved.png")
    hc, flat_c = valley_floors(hc, ocean_c, held | (w_bp > 0.9), zones["mtn"], P, dxc,
                               dbg=args.out if args.debug else None)
    flat_c = np.maximum(flat_c, w_bp)
    ocean_c = open_diagonals(ocean_c)
    hc = np.where(ocean_c, np.minimum(hc, -P["ria_min_depth"]), hc)

    # reef gaps in front of the valleys (coarse drainage outlets)
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), nc, nc, 1e-4)
    rcv, _, A = flow_routing(hf, ocean_c.ravel(), order, nc, nc, dxc)
    lnd = np.flatnonzero(~ocean_c.ravel())
    to_sea = ocean_c.ravel()[rcv[lnd]]
    out_a = np.zeros(nc * nc)
    np.add.at(out_a, rcv[lnd][to_sea], A[lnd][to_sea])
    sg = P["reef_gap_w"] / dxc
    q = ndimage.gaussian_filter(out_a.reshape(nc, nc) / P["reef_gap_a"], sg) * 2 * math.pi * sg ** 2
    gap_c = smoothstep(0.25, 0.9, q)

    # 5. upsample to 4 m and add the volcano
    log(f"backend: {xp.init(cpu)}")
    w_det = white_noise(n, rng)
    w_rid = white_noise(n, rng)
    h, fpw, Kf, plat_f, mtn_f, slope_s = upsample(n, hc, flat_c, K, zones["plat"], zones["mtn"],
                                                  w_det, w_rid, P["k_fine"] / P["k"])
    del w_det, w_rid
    vfoot = np.zeros((n, n), bool)
    vinfo = None
    if v:
        kland = float(np.median(Kf[h > 0]))
        h, vfoot, vinfo = build_volcano(h, v, PX_FINE, P)
        fpw[vfoot] = 0.0
        Kf[vfoot] = P["volc_k_fine"] * kland
        gy, gx = np.gradient(h, PX_FINE)
        slope_s = ndimage.gaussian_filter(np.hypot(gx, gy), 6)
        del gy, gx
    h, ocean = sea_from_contour(h, px=PX_FINE)
    h = plain_texture(h, ocean, fpw, nc, seed, P)
    log(f"upsampled{', volcano built (%d cinder cones)' % len(vinfo['cones']) if v else ''}; "
        f"sea {ocean.mean() * 100:.0f}%")

    # rounded granite crests (deep tropical weathering); the plateau's
    # escarpment and the volcano's cone stay sharp
    h = round_crests(h, ocean, P, keep=(plat_f > 0.3) | vfoot)

    # 6. fine incision (gullies follow the barrancos), then the craters
    h = fine_incision(h, ocean, fpw, Kf, slope_s, plat_f, P, args)
    del Kf, slope_s, fpw
    if v:
        h = volcano_craters(h, v, vinfo, PX_FINE, P)

    # 7. tombolos, then the sea floor and the harbours
    avoid = ndimage.binary_dilation(vfoot, iterations=100) if v else None
    h, ocean, n_tomb = tombolos(h, ocean, avoid, PX_FINE, P, seed)
    harb, sites, shel = harbours(h, ocean, v, vfoot, PX_FINE, P)
    nrng = _rng(seed, 0x5EA)
    noise_c = [_coarse_noise(nc, nrng, 3000.0, 400.0) for _ in range(3)]
    noise_c.insert(3, _coarse_noise(nc, nrng, 6000.0, 1500.0))      # deep-water depth: broad swells
    noise_c.append(_coarse_noise(nc, nrng, 3000.0, 400.0))
    gap_f, shel_f, nW, nF, nD, nB, nP = resample(n, [(gap_c, 1), (shel[:nc, :nc], 1)] + [(f, 1) for f in noise_c])
    h, reef_w = reef_seabed(h, ocean, np.clip(gap_f, 0, 1), harb, shel_f, nW, nF, nD, nB, nP, PX_FINE, P)
    h = fill_sea_pits(h, ocean)
    del gap_f, shel_f, nW, nF, nD, nB, nP, harb
    shore = ocean & ndimage.binary_dilation(~ocean, iterations=2)
    log(f"tombolos: {n_tomb}; reefs along {(reef_w[shore] > 0.5).mean() * 100:.0f}% of the shore; "
        f"{len(sites)} natural deep-water harbour(s)")

    # beaches: low shores graded into a gentle beach face (wet sand at
    # the waterline), not a step left by the 16 m coastline
    h = beach_faces(h, ocean, P)

    # 8. sea karst in the most sheltered bay (Phang Nga, El Nido): a
    # limestone island ringed round a lagoon, sheer islets and stacks; then
    # coral cays out on reef platforms
    isl_f = np.zeros((n, n), np.float32)
    hong = np.zeros((n, n), bool)
    karst_xy = None
    if P["isl_karst"]:
        zk, karst_xy = karst_bay(ocean, vfoot, sites, shel, PX_FINE, P)
        if zk is not None and zk.max() > 0.5:
            isl_f = zk
            if P["isl_hong"]:
                dz = ndimage.distance_transform_edt(ocean[::4, ::4]) * PX_FINE * 4
                sc = np.where(zk[::4, ::4] > 0.6, dz, 0.0)
                room = float(sc.max()) - 150.0
                if room > 1.6 * P["isl_hong_r_min"]:
                    j = int(np.argmax(sc))
                    ky, kx = divmod(j, sc.shape[1])
                    h, hong = hong_island(h, ocean, kx * 4 * PX_FINE, ky * 4 * PX_FINE, _rng(seed, 0x4086), P,
                                          room)
                    isl_f = np.where(ndimage.binary_dilation(hong, iterations=25), 0.0, isl_f).astype(np.float32)
                    ocean = _main_water(h < 0)
            h = karst_islands(h, isl_f, ocean, PX_FINE, _rng(seed, 0x4A57), P)
            ocean &= h < 0
            log(f"sea karst round ({karst_xy[0] / 1000:.1f}, {karst_xy[1] / 1000:.1f}) km"
                + (", with a lagoon island" if hong.any() else ""))
    cays = []
    if P["isl_cays"] > 0:
        h, cays = coral_cays(h, ocean, _rng(seed, 0xCA7), P)
        ocean &= h < 0
        log(f"coral cays: {len(cays)}")
    # no pits left by the karst stage (the lagoon stays as it is)
    h = fill_sea_pits(h, ocean, keep=hong if hong.any() else None)

    # 9. land floor, isolated water, slope cap
    h = land_floor(h, ocean)
    h = finish_water(h, ocean)
    h = slope_cap(h, ocean, ndimage.binary_dilation((isl_f > 0.2) | hong, iterations=8), P)
    # one sea: water outside the main body (e.g. pockets the slope cap cut
    # below 0 at cliff feet) becomes land
    ocean = _main_water(h < 0)
    h = np.where((h < 0) & ~ocean, 0.3, h)
    _, nw = ndimage.label(h < 0, structure=np.ones((3, 3)))

    # sand specks (islets lower than 1 m) go under
    h, ocean = _sink_specks(h, ocean)

    # 10. report and export
    rep = ridge_report(h, ocean, zones, P)
    # the interior/mountain biome follows the terrain (height, feathered),
    # not the layout's zones
    mrng = _rng(seed, 0x317)
    mn, = resample(n, [(_coarse_noise(nc, mrng, 2500.0, 300.0), 1)])
    mtn_f = smoothstep(P["mtn_biome_h"] - 60.0, P["mtn_biome_h"] + 60.0,
                       ndimage.gaussian_filter(h, 6.0) + 50.0 * mn).astype(np.float32)
    log(f"ridge: crest {rep.get('crest_length_km')} of {rep.get('island_length_km')} km, lowest saddle "
        f"{rep.get('lowest_saddle_m')} m, way round {rep.get('route_round_width_m')} m wide; flat "
        f"{rep.get('flat_lt3pct_side')}; other islands {rep.get('other_islands')}")
    half = (n - 1) * PX_FINE / 2
    vland = vfoot & (h >= 0)
    isl = islets_mask(h, ocean, ndimage.binary_dilation(vland, iterations=2), P["islet_max_h"])
    vol_stats = None
    if v:
        vol_stats = {"type": "joined" if v["joined"] else "separate", "rim_m": round(v["H"]),
                     "summit_m": round(float(h[vland].max())) if vland.any() else None,
                     "centre_xy_m": [round(v["cx"] - half), round(half - v["cy"])],
                     "gap_m": round(v["gap"]), "cinder_cones": len(vinfo["cones"]),
                     "lava_flows": len(vinfo["flows"]),
                     "land_km2": round(float(vland.sum()) * PX_FINE ** 2 / 1e6, 1)}
    return export(args, P, theme, h, ocean,
                  {"mtn": mtn_f, "plat": np.maximum(np.maximum(plat_f, isl_f), hong), "volcano": vland,
                   "islands": isl}, {
                      "sea_level_rise_m": round(rise, 1),
                      "pass_approach_grade_pct": [round(g * 100, 1) for g in pass_grades],
                      "infill_km2": round(infill_km2, 1),
                      "ridge": rep,
                      "volcano": vol_stats,
                      "plateau_island_xy_m": None if pl is None else [round(pl["cx"] - half), round(half - pl["cy"])],
                      "tombolos": n_tomb,
                      "karst_islets_xy_m": None if karst_xy is None else
                      [round(karst_xy[0] - half), round(half - karst_xy[1])],
                      "lagoon_island": bool(hong.any()),
                      "coral_cays_xy_m": [[round(x - half), round(half - y)] for x, y in cays],
                      "water_bodies": int(nw),
                      "deep_harbours_xy_m": [[round(x * PX_FINE - half), round(half - y * PX_FINE)]
                                             for x, y in sites],
                      "islets_layer_km2": round(float(isl.sum()) * PX_FINE ** 2 / 1e6, 2),
                  })
