"""South-East Asian tropical islands (theme "islands").

A composite archipelago at the scale of one Very Large map (16.4 km), built
from landforms that occur together on SE Asian islands:
- the main island (granite / old sediments, ~85-105 km^2) divided along its
  long axis by a continuous ridge (Taiwan's Central Range, the Kowloon
  ridge): off-centre, with a steep windward side (headlands, pocket plains
  in its bays, a coastal strip near an open end) and a broad leeward side
  (coastal strand plain, alluvial basins between granite massifs, as on
  Koh Samui or Phuket); the crest stays high and continuous (its saddles
  are whatever the landscape evolution makes: no designed passes), and
  either runs out to headlands at both ends or (isl_ridge_open) drops at
  one end to a lowland gap, the way round;
- other islands of one landform each, standing off-centre on a flat apron
  (beach-ridge plain) on their sheltered side: a second granite island
  (Koh Tao, Lamma), granite islets (domes or ridges with several summits),
  each with a site for a village or industry (a terrace where it has no
  flat land), a limestone plateau island (Nusa Penida: a tilted tableland
  with rolling karst, dry valleys and dolines, sea cliffs on its high side,
  dissected spurs on its low side), broad tombolo isthmuses (Koh Nang
  Yuan, Phi Phi Don); channels of at least isl_channel_min to the main
  island; every island at least isl_edge_keep from the map edges;
- sea karst in the most sheltered bay (Phang Nga, El Nido): sheer limestone
  stacks and pinnacle groups and a limestone island ringed round a lagoon
  open to the sea (Koh Hong); coral cays (one to three, wooded or bare,
  some with sand spits) on irregular reef platforms;
- fringing reefs on gentle coasts, natural deep-water harbours;
- optionally (isl_volcano) a compact stratovolcano with a lava-fan apron,
  joined by a saddle (Camiguin) or across a deep strait (Banda Api).

Pipeline (generate): layout (the way round drawn on its own stream) ->
landscape evolution graded to the paleo coast -> sea-level rise
to the target water share (the volcano to come counts as land) -> inlet
infill (strand plain, bay-head plains, narrow arms and closed-off water
silted up) -> volcano placed -> evolution after the rise (fills held) ->
relief raise -> ridge kept a barrier of moderate height (ensure_ridge) ->
the plateau island rebuilt as a tilted tableland (plateau_table) ->
alluvial plains with a piedmont, swells, fans, knolls and dry channels
(alluvial_fill) and, where there is one, the way round
(ensure_route_round: strand plains built out along the coast until the
lowland is one at a road's grade with the crest zone blocked) -> 4 m
upsampling (hills through smooth displacements; + volcano) -> sea from the
0 m contour -> plain texture -> rounded crests -> fine incision (hollows
it fills get sloping floors on hillsides) -> craters -> tombolos -> a
terrace site on every other island (islet_pads) -> reef sea floor and
harbours, pits filled -> beach faces (no step behind them) -> sea karst
with a lagoon island, coral cays -> land floor, over-steep relief softened,
slope cap -> land pits filled -> report (ridge_report, round_report,
crest_crossing, pad_report, plateau_report) and export. No
rivers: nothing is carved below 0 m inland,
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
from .kernels import diffuse, flow_routing, hand, priority_flood
from .landforms import KARST_DEFAULTS, karst_islands
from .noise import smoothstep, spectral_noise, white_noise
from .render import colorize

from .island_params import ISLAND_OVERRIDES, ISLAND_PARAMS  # noqa: F401  (the theme's parameters)


RIDGE_LEVELS = ("no way round", "way round")   # zones["ridge"]["level"]: the way round at one end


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
    v = dict(H=H, H0=H0, p=p, s_top=s_top, zb=zb, Rb=Rb, r_c=r_c, s_a=s_a, W_a=W_a, r_toe=r_toe,
             lobe_k=k, lobe_a=lobe_a, lobe_ph=rng.uniform(0, 2 * math.pi, k.size),
             crater_r=rcr, crater_d=rng.uniform(P["volc_crater_d_min"], P["volc_crater_d_max"]),
             crater_tilt=rng.uniform(0, 2 * math.pi), seed=int(rng.integers(1 << 30)))
    # old lava fans reaching out as low headlands (bays between them), and
    # the side where the summit crater is breached
    nf = int(rng.integers(5, 10))
    v["fans"] = [(rng.uniform(-math.pi, math.pi), rng.uniform(0.1, 0.3), rng.uniform(0.03, 0.1)) for _ in range(nf)]
    v["breach_th"] = rng.uniform(-math.pi, math.pi)
    return v


def _lobes(th, v):
    out = np.zeros_like(th)
    for k, a, ph in zip(v["lobe_k"], v["lobe_a"], v["lobe_ph"]):
        out += a * np.cos(k * th + ph)
    for tf, wf, af in v.get("fans", ()):
        out += af * np.exp(-(((th - tf + math.pi) % (2 * math.pi) - math.pi) / wf) ** 2)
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
    it stays high over most of the island (no designed passes) and runs out
    to headlands at both ends or (the way round, isl_ridge_open) drops at
    one end to a lowland gap. Granite hill
    massifs with lowland basins between them fill both sides. Around it: an
    optional stratovolcano (isl_volcano; joined by a saddle or across a
    strait), a second granite island with a plain on one side, an optional
    limestone plateau island (a tilted block the evolution dissects) and
    granite islets. zones: hill, mtn (the ridge core), plat, karst, kd,
    s_c, dist_in, plain, spine, d_sp (m across the ridge line), main_land,
    sat_land, volcano (spec or None), plateau (spec or None), sats, main
    (frame), ridge (ends, level of the way round)."""
    side = (nc - 1) * dxc
    seeds = rng.integers(0, 2 ** 62, size=8)
    g = np.random.default_rng(seeds[0])              # geometry
    gn = np.random.default_rng(seeds[1])             # outline and zone noise
    gu = np.random.default_rng(seeds[2])             # uplift and rock noise
    gs = np.random.default_rng(seeds[3])             # other islands
    gr = np.random.default_rng(seeds[5])             # ridge ends
    gp = np.random.default_rng(seeds[6])             # plateau island
    gv = np.random.default_rng(seeds[7])             # variety of the other islands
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
        `apron` of it on its sheltered side, facing the main island; or
        (sat_ridge_p of the bigger ones) a ridge island (Lamma): long, with
        two or three summits along its crest and the apron along its lee
        side."""
        nonlocal sat_pot, sat_u, sat_plain
        ang = gs.uniform(0, math.pi)
        ridge = R >= 450.0 and gv.random() < P["sat_ridge_p"]
        if ridge:
            el = gv.uniform(1.8, 2.4)
        da = (X - sx) * math.cos(ang) + (Y - sy) * math.sin(ang)
        db = -(X - sx) * math.sin(ang) + (Y - sy) * math.cos(ang)
        pot = np.hypot(da / (R * el), db * el / R) + 0.25 * nz + 0.18 * nz_s
        uu = np.where(pot < 1.0, u * np.exp(-np.clip(pot, 0, 1) ** 2 * 1.5) * np.clip(0.75 + 0.35 * nz_u, 0.3, 1.4), 0.0)
        if ridge:
            uu *= 0.75 + 0.35 * np.cos(math.pi * gv.uniform(1.2, 2.2) * da / (R * el) + gv.uniform(0, 2 * math.pi))
        if apron > 0:
            pa = math.atan2(cm[1] - sy, cm[0] - sx) + gs.uniform(-0.9, 0.9)
            scale = R
            if ridge:
                # along the lee side of the ridge, facing the main island
                dm = math.atan2(cm[1] - sy, cm[0] - sx)
                pa = min((ang + math.pi / 2, ang - math.pi / 2),
                         key=lambda q: abs((q - dm + math.pi) % (2 * math.pi) - math.pi))
                scale = R / el
            pr = ((X - sx) * math.cos(pa) + (Y - sy) * math.sin(pa)) / scale + 0.3 * nz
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
    # (no land within isl_edge_keep of the edges after all: a wavy line,
    # not a ruled one, where the land reaches that far)
    ocean |= d_edge < np.maximum(0.55 * margin, P["isl_edge_keep"] + 50.0 + 60.0 * (1.0 + np.clip(nz, -1.0, 1.0)))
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
    # along the axis as a share of the island's real extent on each side
    # (the noisy outline reaches past La), so the ridge runs out near the
    # tips; across the ridge line; towards the ends the line comes back to
    # the island's axis (the island narrows), so the ends have both sides
    L_lo = float(-np.quantile(a[main_land], 0.001))
    L_hi = float(np.quantile(a[main_land], 0.999))
    a_n = np.where(a < 0, a / L_lo, a / L_hi)
    off = P["isl_spine_off"] * (1.0 - 0.8 * smoothstep(0.35, 0.9, np.abs(a_n)))
    # towards the ends the line follows the land's own middle (a curved or
    # lobed tail), so it runs out near the tip, not off the side
    ab = np.arange(float(a[main_land].min()), float(a[main_land].max()) + 100.0, 100.0)
    ib = np.clip(np.searchsorted(ab, a[main_land]) - 1, 0, ab.size - 1)
    cnt = np.bincount(ib, minlength=ab.size)
    cb = np.bincount(ib, weights=b[main_land], minlength=ab.size) / np.maximum(cnt, 1)
    cb = np.interp(np.arange(ab.size), np.flatnonzero(cnt > 0), cb[cnt > 0])
    cb = ndimage.gaussian_filter1d(cb, 5.0, mode="nearest")
    w_end = smoothstep(0.55, 0.85, np.abs(a_n))
    d_sp = b - (1.0 - w_end) * (sig * off * Lb + 0.12 * Lb * wob) - w_end * np.interp(a, ab + 50.0, cb)
    steep = sig * d_sp > 0
    w = np.where(steep, P["isl_spine_w_steep"], P["isl_spine_w_broad"]) * Lb
    across = np.exp(-(d_sp / w) ** 2)
    # (the hill country round the ridge keeps its old breadth: only the
    # steep spine itself is narrower)
    w_h = np.where(steep, P["isl_hills_w_steep"], P["isl_hills_w_broad"]) * Lb
    across_h = np.exp(-(d_sp / w_h) ** 2)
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
    # the way round (own stream: the rest of the map is the same either
    # way): 0 none (the ridge runs out to headlands at both ends), 1 at one
    # end (a lowland gap, joined by a strand plain); no designed passes,
    # the crest's saddles are whatever the evolution makes
    lr = np.random.default_rng([int(seeds[5]), 0x0BE7])
    level = int(lr.integers(0, 2)) if int(P["isl_ridge_open"]) < 0 else min(int(P["isl_ridge_open"]), 1)
    has_round = level == 1
    if not has_round:
        ends = (False, False)
    elif not (ends[0] or ends[1]):
        ends = (True, False) if lr.random() < 0.5 else (False, True)
    e_open = [gr.uniform(P["ridge_end_min"], P["ridge_end_max"]) for _ in range(2)]
    # the gap must lie where the island is: an open end stops at least
    # ridge_gap_min (share of the half-length) before the ridge line leaves
    # the land (an off-centre line can reach the coast before the tip)
    # (the land within 800 m of the line: a small bay across it does not count)
    line = ndimage.binary_closing(main_land & (np.abs(d_sp) < 800.0), iterations=int(300.0 / dxc))
    lab_l, nl_l = ndimage.label(line, structure=np.ones((3, 3)))
    if nl_l:
        ci = lab_l[np.unravel_index(np.argmin(np.where(line, np.abs(a) + np.abs(d_sp), np.inf)), a.shape)]
        on = (lab_l == ci) & (np.abs(d_sp) < 2.0 * dxc)
        if on.any():
            tips = (float(-a_n[on].min()), float(a_n[on].max()))
            e_open = [max(0.35, min(e, t - P["ridge_gap_min"])) for e, t in zip(e_open, tips)]
    lo_end = e_open[0] if ends[0] else P["ridge_closed_end"]
    hi_end = e_open[1] if ends[1] else P["ridge_closed_end"]
    along = smoothstep(lo_end + 0.12, lo_end, -a_n) * smoothstep(hi_end + 0.12, hi_end, a_n)
    # beyond an open end a lowland gap crosses the whole island (the way
    # round the ridge); past it the tip is lowland too or rises again into
    # a small hill massif
    # its edges wander strongly (two octaves), so no straight hill front
    gnz = (spectral_noise(nc, gr, beta=3.0, lmax=4000 / dxc, lmin=1000 / dxc, pad=1.3)
           + 0.5 * spectral_noise(nc, gr, beta=2.6, lmax=1200 / dxc, lmin=300 / dxc, pad=1.3))
    endlow = np.zeros_like(a_n)
    tips = [gr.random() < P["ridge_tip_massif"] for _ in range(2)]
    for side_open, e, x, tip in ((ends[0], lo_end, -a_n, tips[0]), (ends[1], hi_end, a_n, tips[1])):
        if not side_open:
            continue
        xx = x + 0.1 * gnz
        band = smoothstep(e + 0.06, e + 0.12, xx)
        if tip:
            band *= 1.0 - smoothstep(e + 0.3, e + 0.38, xx)
        endlow = np.maximum(endlow, band)
    sad = spectral_noise(nc, gn, beta=2.6, lmax=5000 / dxc, lmin=1500 / dxc, pad=1.3,
                         aniso=(phi + math.pi / 2, 2.5))
    saddle = 1.0 - P["isl_saddle_depth"] * smoothstep(-0.2, 1.2, sad)
    # pocket plains along the steep side's coast: small bays with flat
    # floors between the spurs (Koh Phangan's east coast)
    steep_out = np.clip(sig * d_sp / ((1.0 - P["isl_spine_off"]) * Lb), 0.0, None)
    # near an open end a coastal strip runs along the steep side's foot (as
    # on Taiwan's east coast), so the way round reaches that side's bays
    # (their inner edges wander: no hill front parallel to the coast)
    edge_n = spectral_noise(nc, gv, beta=2.8, lmax=2500 / dxc, lmin=350 / dxc, pad=1.3)
    edge_n /= edge_n.std() + 1e-9
    wrap = smoothstep(P["ridge_wrap_w"] + 250.0, P["ridge_wrap_w"], dist_in + 220.0 * edge_n) * main_land
    ew = np.zeros_like(a_n)
    if ends[0]:
        ew = np.maximum(ew, wrap * smoothstep(lo_end - P["ridge_wrap"], lo_end - P["ridge_wrap"] + 0.1, -a_n))
    if ends[1]:
        ew = np.maximum(ew, wrap * smoothstep(hi_end - P["ridge_wrap"], hi_end - P["ridge_wrap"] + 0.1, a_n))
    # the strip never erases the ridge's core, except close to the ridge's
    # end where it must join the gap
    near_end = np.zeros_like(a_n)
    if ends[0]:
        near_end = np.maximum(near_end, smoothstep(lo_end, lo_end + 0.04, -a_n))
    if ends[1]:
        near_end = np.maximum(near_end, smoothstep(hi_end, hi_end + 0.04, a_n))
    ew *= 1.0 - smoothstep(0.3, 0.6, across) * (1.0 - near_end)
    endlow = np.maximum(endlow, ew)
    pn = spectral_noise(nc, gn, beta=3.0, lmax=3500 / dxc, lmin=900 / dxc, pad=1.3)
    pocket = (smoothstep(0.4, 0.75, steep_out) * smoothstep(P["isl_pocket_q"] - 0.3, P["isl_pocket_q"] + 0.3, pn)
              * steep * main_land)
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
    bench = smoothstep(P["isl_bench_w"] + 200.0, P["isl_bench_w"], dist_in + 180.0 * edge_n) * (~steep) * main_land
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
    core = smoothstep(0.3, 0.7, across_h * along)
    hill = (np.maximum(smoothstep(q - 0.3, q + 0.3, hm), core) * (1.0 - plain) * (1.0 - endlow)
            * (1.0 - 0.85 * pocket) * main_land)
    hill = np.maximum(hill, np.where(sat_land, 1.0 - 0.9 * sat_plain, 0.0))
    spine = across * along * saddle * (1.0 - 0.6 * pocket) * (1.0 - ew)
    # lowland: its alluvial fill stands higher (alluvial_fill)
    low = np.clip(1.0 - hill, 0.0, 1.0) * (main_land | sat_land) * (1.0 - smoothstep(0.15, 0.4, spine))
    hn = spectral_noise(nc, gu, beta=2.6, lmax=5000 / dxc, lmin=1500 / dxc, pad=1.3)
    # the hill uplift falls off away from the ridge line on the main island:
    # foothills and rolling hill country towards the plains, not mountain
    # flanks all the way to the coast
    foot = np.where(main_land, P["isl_hill_far"] + (1.0 - P["isl_hill_far"])
                    * np.exp(-(d_sp / (P["isl_hill_far_w"] * w_h)) ** 2), 1.0)
    U = (P["isl_u_low"] + (P["isl_u_hill"] - P["isl_u_low"]) * hill * foot * np.clip(1.0 + 0.35 * hn, 0.3, 2.0)
         + P["isl_u_spine"] * spine ** 1.5 * main_land + sat_u
         # the foothills: a lower, broader uplift round the narrow spine
         + P["isl_u_foothill"] * (across_h * along * saddle * (1.0 - 0.6 * pocket) * (1.0 - ew)) ** 1.5 * main_land)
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
    # rolling foothills: gentler threshold slopes away from the ridge
    near_r = np.exp(-(d_sp / (P["isl_steep_w"] * w)) ** 2)
    s_c = np.where(main_land, np.tan(np.radians(P["isl_far_s_c_deg"] + (P["s_c_deg"] - P["isl_far_s_c_deg"])
                                                 * near_r)), s_c)
    # the islets' domes a little gentler (their raised, noisy flanks would
    # otherwise reach the slope cap and be planed into facets)
    s_c = np.where(sat_land & ~main_land, math.tan(math.radians(P["sat_s_c_deg"])), s_c)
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
             "ridge": dict(ends=ends, lo_end=lo_end, hi_end=hi_end,
                           level=level, round=has_round,
                           lo_m=lo_end * L_lo, hi_m=hi_end * L_hi, L_lo=L_lo, L_hi=L_hi,
                           crest_max=float(gr.uniform(P["ridge_crest_max_min"], P["ridge_crest_max_max"])))}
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


def plateau_table(hc, ocean_c, zones, dxc, P, seed):
    """The limestone plateau island as a tableland (Nusa Penida), rebuilt
    after the evolution:
    - its outline: the drowned evolved coast smoothed (no star arms of
      spurs between drowned valleys) with gentle lobes;
    - the block: tilted, rising from a small coastal flat on its down-tilt
      side at plateau_ramp (a winding road climbs the flank) and flattening
      into the tableland of its upper half, isl_plateau_top_* high as its
      size allows; rolling karst relief on the top (low knolls and hollows,
      plateau_roll m) and dry valleys following the evolved drainage,
      shallow on the top and deeper down the flank (broad spurs between);
    - the edges: on the up-tilt side sea cliffs (isl_plateau_cliff_deg)
      from the shore to the brink, steep dissected slopes
      (isl_plateau_edge_low) on the sides; the brink rounded there;
    - the town site in the middle of the top, where the karst is calmer.
    Returns the heights, the sea mask, info (top height, the calm site,
    the top's weight for dolines) or None."""
    pl = zones["plateau"]
    if pl is None:
        return hc, ocean_c, None
    pm0 = pl["mask"] & ~ocean_c
    if pm0.sum() < 50:
        return hc, ocean_c, None
    rng = _rng(seed, 0x9A7)
    nc = hc.shape[0]
    # the outline: smoothed and lobed, inside the plateau's own footprint
    lob = spectral_noise(nc, rng, beta=2.6, lmax=1200 / dxc, lmin=180 / dxc, pad=1.3)
    f = ndimage.gaussian_filter(pm0 * 1.0, 150.0 / dxc) + P["plateau_lobe"] * lob
    room = ndimage.binary_dilation(pl["mask"], iterations=int(150.0 / dxc)) & ~(~ocean_c & ~pm0)
    land = (f > 0.5) & room
    lab, nl = ndimage.label(land)
    if nl == 0:
        return hc, ocean_c, None
    land = ndimage.binary_fill_holes(lab == int(np.argmax(np.bincount(lab.ravel())[1:])) + 1)
    oc = (ocean_c & ~land) | (pm0 & ~land)
    dco = ndimage.distance_transform_edt(land) * dxc
    r_eff = math.sqrt(land.sum() * dxc * dxc / math.pi)
    top_hi = min(rng.uniform(P["isl_plateau_top_min"], P["isl_plateau_top_max"]), 0.25 * r_eff)
    # the drainage of the evolved surface: dry valleys on the top, valleys
    # through the down-tilt slope
    sub = land | ndimage.binary_dilation(land, iterations=2)
    hloc = np.where(sub, hc, -1.0)
    hf, order, _ = priority_flood(hloc.ravel(), (~sub).ravel(), nc, nc, 1e-4)
    _, _, A = flow_routing(hf, (~sub).ravel(), order, nc, nc, dxc)
    A = A.reshape(hc.shape)
    vw = ndimage.gaussian_filter(smoothstep(0.03e6, 0.5e6, A) * land, 3.0)
    vw = np.clip(vw / max(float(vw.max()), 1e-6) * 1.6, 0.0, 1.0)
    # the block: tilted across the island's own land (tl 0 at the down-tilt
    # coast, 1 at the up-tilt one), steepest (plateau_ramp) where it comes
    # down to the sea and flattening towards the up-tilt brink, z = top
    # (1 - (1 - tl)^p): the down-tilt flank is the way up (a winding road
    # climbs it), the upper half is the tableland
    yy, xx = np.mgrid[0:nc, 0:nc]
    ca, sa = math.cos(pl["tilt"]), math.sin(pl["tilt"])
    proj = (xx * dxc - pl["cx"]) * ca + (yy * dxc - pl["cy"]) * sa
    pmn, pmx = float(proj[land].min()), float(proj[land].max())
    L_t = max(pmx - pmn, 1.0)
    tl = np.clip((proj - pmn) / L_t, 0.0, 1.0)
    top_hi = min(top_hi, P["plateau_ramp"] * L_t / 1.8)
    pw = float(np.clip(P["plateau_ramp"] * L_t / top_hi, 1.6, 2.4))
    z_blk = top_hi * (1.0 - (1.0 - tl) ** pw)
    # cliffs only along parts of the up-tilted side (elsewhere the edge is a
    # dissected slope): a noise along the rim decides
    rim_n = spectral_noise(nc, _rng(seed, 0x9A8), beta=2.6, lmax=1800 / dxc, lmin=350 / dxc, pad=1.3)
    rim_n /= float(rim_n[land].std()) + 1e-9
    up = smoothstep(0.65, 0.9, tl) * smoothstep(-0.6, 0.4, rim_n)
    # the town site: the middle of the upper half, where the karst is calmer
    s_e = P["isl_plateau_edge_low"] + (math.tan(math.radians(P["isl_plateau_cliff_deg"]))
                                        - P["isl_plateau_edge_low"]) * up
    env0 = 2.0 + s_e * dco
    tab0 = land & (tl > 0.55) & (z_blk <= env0)
    dtab = ndimage.distance_transform_edt(tab0) if tab0.any() else dco
    cy, cx = np.unravel_index(int(np.argmax(dtab)), dtab.shape)
    calm = smoothstep(150.0, 450.0, np.hypot(yy - cy, xx - cx) * dxc)
    roll = spectral_noise(nc, rng, beta=2.8, lmax=1500 / dxc, lmin=350 / dxc, pad=1.3)
    roll /= roll[land].std() + 1e-9
    # rolling karst on the top, dry valleys shallow there and deeper down
    # the flank, where they part it into broad spurs
    dv = P["plateau_dry_valley"] * (0.5 + 2.5 * (1.0 - tl) ** 1.5) * vw * (0.4 + 0.6 * calm)
    # ... and valleys cutting back into the rim all round where the drainage
    # leaves the top (bays and spurs in the edge, not a smooth puck)
    dv = dv + P["plateau_rim_valley"] * vw * (1.0 - smoothstep(0.0, 450.0, dco)) * (0.4 + 0.6 * calm)
    sg = 300.0 / dxc
    hs = ndimage.gaussian_filter(np.where(land, hc, 0.0), sg) / np.maximum(ndimage.gaussian_filter(land * 1.0, sg), 1e-3)
    rel = np.clip(hc - hs, -50.0, 40.0)
    z_tab = (z_blk + P["plateau_roll"] * roll * (0.3 + 0.7 * calm) * smoothstep(0.2, 0.6, tl) - dv
             + 0.35 * rel * (1.0 - smoothstep(0.3, 0.6, tl)) * smoothstep(0.0, 200.0, dco))
    # a small coastal flat where the flank meets the sea
    down = 1.0 - smoothstep(0.15, 0.35, tl)
    z_flat = 1.5 + 0.02 * np.minimum(dco, 160.0) + P["plateau_ramp"] * np.maximum(dco - 160.0, 0.0)
    z_tab = np.where(down > 0, z_tab * (1.0 - down) + np.minimum(z_tab, z_flat) * down, z_tab)
    # the edges: sea cliffs up-tilt, steep wooded slopes on the flanks
    # (dissected), nothing extra where the block itself comes down
    reach = np.maximum(top_hi * 0.85 / np.maximum(s_e, 0.05), 50.0)
    dis = (1.0 - up) * (1.0 - smoothstep(0.3, 1.0, dco / reach))
    z_edge = env0 + dis * (0.6 * rel - np.minimum(0.3 * top_hi * vw, 0.5 * (env0 - 2.0)))
    # the brink: rounded on the flanks, sharp at the cliffs
    k = 6.0 + 30.0 * (1.0 - up)
    hh = np.clip(k - np.abs(z_tab - z_edge), 0.0, None) / k
    z = np.minimum(z_tab, z_edge) - hh * hh * k / 4.0
    out = np.where(land, np.maximum(z, 1.0), np.where(oc & pm0, -3.0, hc))
    # the low coast is kept smooth at 4 m (no gullies notching the shore)
    info = dict(top=float(top_hi), site=(int(cy), int(cx)), land=land,
                spur=land * smoothstep(20.0, 6.0, out),
                table=(land & (tl > 0.5) & (z_tab <= z_edge + 1.0)).astype(np.float64))
    return out, oc, info


def dolines(h, ocean, table, px, rng, P):
    """A few dolines (closed karst hollows) on the plateau's top, cut after
    the fine incision: irregular bowls plateau_doline_* across. Returns the
    heights and their footprint (kept from the pit fill)."""
    n = h.shape[0]
    keep = np.zeros(h.shape, bool)
    cand = np.flatnonzero((table[::8, ::8] > 0.9).ravel())
    if cand.size == 0:
        return h, keep
    nd_ = int(rng.integers(P["plateau_dolines_min"], P["plateau_dolines_max"] + 1))
    placed = []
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
        # one to three merged hollows (a compound doline, an uvala), each
        # lobed, with a noisy rim and a soil-floored bottom
        bowl = np.zeros(Y.shape)
        for k in range(int(rng.integers(1, 4))):
            Rk = R * (1.0 if k == 0 else rng.uniform(0.45, 0.8))
            ang = rng.uniform(0, 2 * math.pi)
            off = 0.0 if k == 0 else rng.uniform(0.5, 0.9) * R
            ky, kx = cy + off * math.sin(ang) / px, cx + off * math.cos(ang) / px
            th = np.arctan2(Y - ky, X - kx)
            irr = (1.0 + 0.2 * np.cos(2 * th + rng.uniform(0, 6.3)) + 0.12 * np.cos(3 * th + rng.uniform(0, 6.3))
                   + 0.07 * np.cos(5 * th + rng.uniform(0, 6.3)))
            r = np.hypot(Y - ky, X - kx) * px / (Rk * irr) + 0.12 * pn
            bowl = np.maximum(bowl, D * (Rk / R) ** 0.7 * np.clip(1.0 - r * r, 0.0, None) ** 1.4)
        bm = 0.85 * float(bowl.max())
        bowl = np.where(bowl > bm, bm + 0.3 * (bowl - bm), bowl)
        win = h[y0:y1, x0:x1]
        win -= bowl
        keep[y0:y1, x0:x1] |= bowl > 0.3
        placed.append((cy, cx))
    return h, keep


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


def _open_noisy(mask, r, nz, amp=0.35):
    """An opening by a disk whose radius (r cells) wanders with the field nz
    (std ~1) by +-amp: the kept water ends in irregular coves, not in
    semicircles."""
    rr = r * np.clip(1.0 + amp * nz, 0.4, 1.8)
    core = ndimage.distance_transform_edt(mask) > rr
    return (ndimage.distance_transform_edt(~core) <= rr) & mask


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
    # (the coves left at the fills' and arms' ends: irregular, not round)
    on_rng = _rng(seed, 0xBA2)
    onz = spectral_noise(ny, on_rng, beta=2.4, lmax=900 / dxc, lmin=120 / dxc, pad=1.3)
    onz /= float(onz.std()) + 1e-9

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
        f = _open_noisy(f, P["bay_open"] / 2 / dxc, onz[y0:y1, x0:x1]) | (f & (gd < 2.5 * dxc))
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
    # no plain builds out towards the other islands: a channel of at least
    # isl_channel_min stays open (ships or a long bridge)
    lab_m, nm = ndimage.label(~ocean, structure=np.ones((3, 3)))
    if nm > 1:
        other = ~ocean & (lab_m != int(np.argmax(np.bincount(lab_m.ravel())[1:])) + 1)
        fill &= ndimage.distance_transform_edt(~other) * dxc >= P["isl_channel_min"]
    oc &= ~fill

    # (2) narrow arms (dead ends only), beyond a short cove
    wide = _open_noisy(oc, P["infill_w"] / 2 / dxc, onz)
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
    r_out = v["r_c"] * (1.0 + max(1.1 * float(np.abs(v["lobe_a"]).sum()),
                                  float(_lobes(np.linspace(-math.pi, math.pi, 721), v).max()))
                        + 3.0 * P["volc_coast_irr"])
    lim = r_out + max(0.85 * P["isl_edge_margin"], P["isl_edge_keep"] + 50.0)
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


def _ring_noise(rng, Mt, sig):
    """Smooth periodic noise round a circle (Mt samples, correlation sig
    samples), std 1."""
    f = ndimage.gaussian_filter1d(rng.standard_normal(Mt), sig, mode="wrap")
    return f / (f.std() + 1e-12)


def _ring_sample(f, th):
    Mt = f.size
    x = (th % (2 * math.pi)) / (2 * math.pi) * Mt
    return np.interp(x, np.arange(Mt + 1), np.concatenate([f, f[:1]]))


def build_volcano(h, v, px, P):
    """Add the stratovolcano to the 4 m heights `h`; returns the new
    heights, the footprint mask and info for the craters.

    The cone (volcano_spec) has lava-fan lobes on its lower flanks and old
    lava fans reaching out as low headlands. Barrancos are the zero lines of
    a smooth noise field on a polar grid, stretched down the slope
    (volc_gully_lr): radial gullies that wander, branch and die out
    irregularly, V-shaped, deepest on the steep mid-flank and shallowing
    into the apron, with smooth planezes between; each starts at its own
    height (some at the crater rim, which they notch) and has its own width;
    finer generations start lower down. The crater's breach continues as
    the deepest barranco. Parasitic cinder cones (~30 deg flanks) are cut by
    the barrancos and gullied, except the young ones that feed a lava flow:
    young flows start at such a vent (a cinder or spatter cone, breached
    towards the flow), bury the gullies they cross and end in lava deltas.
    The craters are cut after the fine incision (which fills pits). The cone
    joins the terrain below with a smooth maximum."""
    n = h.shape[0]
    rng = np.random.default_rng([v["seed"], 1])
    H0, zb, p, Rb, rc = v["H0"], v["zb"], v["p"], v["Rb"], v["r_c"]
    # (the lobed, fanned coast reaches far beyond the cone's base: the window
    # must hold it, or its edge cuts straight coasts)
    lob_max = float(np.abs(v["lobe_a"]).sum()) + sum(f_[2] for f_ in v.get("fans", ())) + 0.15
    Rext = max(Rb, rc) * (1.0 + lob_max) + 300.0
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
    # an irregular coast (lava headlands and coves at every scale; the
    # lobes alone leave straight chords between their bulges); own stream
    crng = np.random.default_rng([v["seed"], 7])
    irr = np.zeros(1440)
    amps = ((5.0, 0.8), (10.0, 1.0), (20.0, 0.6), (40.0, 0.35), (80.0, 0.2))
    for k_, a_ in amps:
        irr += a_ * _ring_noise(crng, 1440, 1440 / (2 * math.pi * k_))
    irr *= P["volc_coast_irr"] / math.sqrt(sum(a_ * a_ for _, a_ in amps))
    lob = lob + _ring_sample(irr, th) * smoothstep(0.55 * rc, 0.9 * rc, r)
    del irr
    re = r / (1.0 + lob)
    rho = re / Rb
    z0 = zb + (H0 - zb) * np.clip(1.0 - rho, 0.0, 1.0) ** p
    # the apron: a gentle ramp to the coast, steeper under water
    za = np.where(re < rc, v["s_a"] * (rc - re), -0.12 * (re - rc))
    ka = 22.0                                         # a soft toe, not a ring
    hk = np.clip(ka - np.abs(z0 - za), 0.0, None) / ka
    z0 = np.maximum(z0, za) + hk * hk * ka / 4.0
    del za, hk
    # the summit inside the crater rim: a low dome (the crater comes later)
    rcr = v["crater_r"]
    z0 = np.minimum(z0, v["H"] + 8.0 * np.clip(1.0 - (r / rcr) ** 2, 0.0, 1.0))
    slope0 = v["s_top"] * np.clip(1.0 - rho, 0.0, 1.0) ** (p - 1.0)
    rt = v["r_toe"]
    # old lava lobes on the apron: a broad, low swell (none at the shore)
    swell = spectral_noise(m, rng, beta=3.0, lmax=900 / px, lmin=180 / px)[:ny, :nx]
    z0 = z0 + 2.5 * swell * smoothstep(rt - 300.0, rt + 100.0, re) * (1.0 - smoothstep(rc - 350.0, rc - 120.0, re))
    # the cone's toe (where the barrancos die out) wanders round it
    rt_th = rt * (1.0 + 0.12 * _ring_sample(_ring_noise(rng, 720, 18.0), th))

    # parasitic cinder cones on the flanks (before the barrancos, which cut them)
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
        cones.append(dict(x=ccx, y=ccy, H=rng.uniform(P["volc_cone_h_min"], P["volc_cone_h_max"]),
                          ang=ang, vent=False, kind="cinder"))
    # young lava flows, each from a vent: a cinder cone, or a small spatter
    # cone where the flow starts
    nfl = int(rng.integers(P["volc_flows_min"], P["volc_flows_max"] + 1))
    flows = []
    for i in range(nfl):
        free = [c for c in cones if not c["vent"]]
        if free and rng.random() < 0.6:
            c = free[int(rng.integers(len(free)))]
            th0 = c["ang"]
        else:
            th0 = rng.uniform(-math.pi, math.pi)
            c = None
        if any(abs((th0 - f_["th"] + math.pi) % (2 * math.pi) - math.pi) < 0.8 for f_ in flows):
            continue
        if c is None:
            rv = rng.uniform(0.3, 0.6) * rt
            c = dict(x=rv * math.cos(th0), y=rv * math.sin(th0), H=rng.uniform(18.0, 35.0), ang=th0,
                     vent=True, kind="spatter")
            if any(math.hypot(c["x"] - q["x"], c["y"] - q["y"]) < 400.0 for q in cones):
                continue
            cones.append(c)
        c["vent"] = True
        c["breach"] = th0                                # breached downslope, where the flow leaves
        flows.append(dict(th=th0, r0=math.hypot(c["x"], c["y"]), cone=c))
    zc_all = np.full(r.shape, -np.inf)
    young = np.zeros(r.shape)
    for c in cones:
        Hc = c["H"]
        Rc = Hc / 0.58 / 0.62
        c["R"] = Rc
        c["r_rim"] = 0.38 * Rc
        thc = np.arctan2(Y - c["y"], X - c["x"])
        dd = np.hypot(X - c["x"], Y - c["y"])
        d = dd * (1.0 + 0.1 * np.cos(2 * thc + rng.uniform(0, 6.3)) + 0.07 * np.cos(3 * thc + rng.uniform(0, 6.3))
                  + 0.04 * np.cos(5 * thc + rng.uniform(0, 6.3)))
        t = np.clip((Rc - d) / (Rc - c["r_rim"]), 0.0, 1.0)
        zc = Hc * (0.35 * t * t * (3.0 - 2.0 * t) + 0.65 * t)   # straight flanks, rounded foot and rim
        if not c["vent"]:
            # an older cone: a few gullies of different depth on its flanks
            gn = _ring_noise(rng, 512, 512 / (math.pi * rng.uniform(4, 7)))
            ga = 0.5 + 0.5 * np.tanh(_ring_sample(_ring_noise(rng, 512, 30.0), thc))
            gd = 0.16 * Hc * ga * smoothstep(c["r_rim"], 1.5 * c["r_rim"], dd) * (1.0 - smoothstep(0.7 * Rc, Rc, dd))
            zc = zc - gd * smoothstep(1.0, 0.3, np.abs(_ring_sample(gn, thc)) / 0.3) * (zc > 0)
        else:
            young = np.maximum(young, smoothstep(1.3 * Rc, 0.9 * Rc, dd))
        zc_all = np.where(zc > 0, np.maximum(zc_all, z0 + zc), zc_all)
    zs = np.maximum(z0, zc_all)

    # barrancos: zero lines of radially stretched polar noise, three
    # generations; each gully starts at its own distance and has its own width
    Mt, Mr = 2048, 320
    dr = Rext / (Mr - 1)
    sf = 0.3 + 0.7 * smoothstep(0.03, 0.3, slope0)
    # the barrancos shallow out to small channels across the apron and stop above the shore
    fade = (0.08 + 0.92 * (1.0 - smoothstep(rt_th - 450.0, rt_th + 150.0, re))) * (1.0 - smoothstep(rc - 300.0, rc, re))
    N0, D0, t0 = P["volc_gully_n"], P["volc_gully_d"], P["volc_gully_t"]
    depth = np.zeros_like(r)
    for N, D, h_lo, h_hi, lr in ((N0, D0, 1.05 * rcr, 0.35 * rt, 1.0),
                                 (2.3 * N0, 0.5 * D0, 0.25 * rt, 0.55 * rt, 0.7),
                                 (5.0 * N0, 0.25 * D0, 0.45 * rt, 0.75 * rt, 0.45)):
        sig_t = Mt / (math.pi * N)
        f = _polar_field(rng, Mt, Mr, sig_t, lr * P["volc_gully_lr"] / dr)
        amp = _polar_field(rng, Mt, Mr, 2 * sig_t, 1.5 * P["volc_gully_lr"] / dr)
        wid = _polar_field(rng, Mt, Mr, sig_t, 0.6 * P["volc_gully_lr"] / dr)
        hd = _ring_noise(rng, Mt, 0.7 * sig_t)
        fs = _polar_sample(f, re, th, dr)
        nf = np.abs(fs)
        # only the zero lines crossed one way round: a zero line that turns
        # back (the end of a noise blob) would cut a U-shaped trench
        dth = 0.25 * sig_t * 2 * math.pi / Mt
        side = smoothstep(0.0, 0.12, _polar_sample(f, re, th + dth, dr) - _polar_sample(f, re, th - dth, dr))
        a = 0.75 + 0.35 * np.clip(_polar_sample(amp, re, th, dr), -1.5, 1.5)
        head = h_lo + (h_hi - h_lo) * (0.5 + 0.5 * np.tanh(1.2 * _ring_sample(hd, th)))
        # wider gullies (in noise units) near the summit: sharp ridges there
        tt = t0 * (1.0 + 0.6 * (1.0 - smoothstep(0.0, 0.6 * rt, re))) * \
            np.clip(1.0 + 0.4 * _polar_sample(wid, re, th, dr), 0.4, 1.8)
        on = smoothstep(head, head + 0.12 * rt, re)
        # incised: steep walls, a sharp shoulder, a narrow floor
        depth = np.maximum(depth, D * a * on * fade * sf * side * smoothstep(1.0, 0.3, nf / tt))
        del f, amp, wid, nf, a, fs, side
    # the crater's breach continues as the deepest barranco, wandering a little
    wn = _ring_noise(rng, 512, 20.0)
    wob = 70.0 * np.interp(np.clip(re / Rext, 0, 1) * 511, np.arange(512), wn) / np.maximum(re, 60.0)
    s_b = re * np.abs((th - v["breach_th"] - wob + math.pi) % (2 * math.pi) - math.pi)
    wb = 0.3 * rcr + 0.05 * np.maximum(re - rcr, 0.0)
    Db = (0.9 * D0 * smoothstep(0.8 * rcr, 1.2 * rcr, re) * (1.0 - smoothstep(0.3 * rt, 0.7 * rt, re))
          + 0.5 * D0 * smoothstep(0.3 * rt, 0.7 * rt, re)) * fade
    depth = np.maximum(depth, Db * np.clip(1.0 - s_b / wb, 0.0, 1.0) ** 1.3)
    # no channel reaches below the sea; young vents are not gullied
    depth *= smoothstep(2.0, 14.0, z0) * (1.0 - young)
    z = zs - depth
    # roughness, stronger on the steep upper cone, none on the low apron (a smooth coast)
    rough = spectral_noise(m, rng, beta=2.2, lmax=150 / px, lmin=12 / px)[:ny, :nx]
    z += (0.3 + 2.0 * slope0) * 0.5 * rough * (rho < 1.0) * smoothstep(4.0, 20.0, z0)
    lump = spectral_noise(m, rng, beta=2.5, lmax=200 / px, lmin=25 / px)[:ny, :nx]

    # the young lava flows, from their vents down to the sea
    fl = np.zeros_like(r)
    for fd in flows:
        th0, c = fd["th"], fd["cone"]
        r0 = fd["r0"] + 0.4 * c["R"]
        r1 = rc * (1.0 + _lobes(np.array([th0]), v)[0]) + rng.uniform(150.0, 450.0)
        T = rng.uniform(P["volc_flow_t_min"], P["volc_flow_t_max"])
        w1 = rng.uniform(P["volc_flow_w_min"], P["volc_flow_w_max"])
        w0 = max(0.25 * w1, 0.6 * c["R"])
        # the axis wanders gently down the slope
        kk = rng.uniform(2.0, 4.0)
        ph = rng.uniform(0, 2 * math.pi)
        wob = 0.35 * w1 * np.sin(kk * math.pi * (re - r0) / (r1 - r0) + ph) * smoothstep(r0, r0 + 400.0, re)
        dth = (th - th0 + math.pi) % (2 * math.pi) - math.pi
        s = np.abs(re * dth - wob)
        u = np.clip((re - r0) / (r1 - r0), 0.0, 1.2)
        w = w0 + (w1 - w0) * np.sqrt(np.clip(u, 0.0, 1.0))
        # rounded, lobate front (an elliptic cap), levees along the margins
        cap = 0.7 * w1
        q = np.sqrt((np.maximum(re - (r1 - cap), 0.0) / cap) ** 2 + (s / w) ** 2) * (1.0 + 0.1 * lump)
        q *= 1.0 + 0.12 * np.sin(5.0 * np.arctan2(s, np.maximum(re - (r1 - cap), 1e-3)) + ph)
        lat = smoothstep(1.0, 0.75, q) * (1.0 + 0.15 * np.exp(-((q - 0.82) / 0.07) ** 2))
        lon = smoothstep(r0 - 0.5 * c["R"], r0 + 200.0, re)     # out of the vent's breach
        thick = T * (0.6 + 0.4 * u) * lat * lon
        fl = np.maximum(fl, thick)
        fd.update(r1=r1, T=T, w=w1)
    # aa lava: hummocky, rough surface
    z = np.where(fl > 0.05, np.maximum(z, z0 + fl * (1.0 + 0.08 * lump)), z)

    vz = np.where(rho < 1.0, z, -1e9)
    hb = h[y0:y1, x0:x1]
    k = 6.0
    hh = np.clip(k - np.abs(vz - hb), 0.0, None) / k
    out = h.copy()
    out[y0:y1, x0:x1] = np.maximum(hb, vz) + hh * hh * k / 4.0
    foot = np.zeros(h.shape, bool)
    foot[y0:y1, x0:x1] = (rho < 1.0) & (vz >= hb - 1.0) & ((re < rc + 60.0) | (fl > 1.0))
    info = dict(cones=[dict(x=c["x"] + v["cx"], y=c["y"] + v["cy"], H=c["H"], R=c["R"], r_rim=c["r_rim"],
                            vent=c["vent"], breach=c.get("breach"), kind=c["kind"]) for c in cones],
                flows=[dict(th=f_["th"], r1=f_["r1"], T=f_["T"], w=f_["w"]) for f_ in flows])
    return out, foot, info


def volcano_craters(h, v, info, px, P):
    """Cut the summit crater and the cinder cones' craters into the heights
    (after the fine incision, which fills pits). Eroded, not stamped: an
    irregular, scalloped outline (low harmonics and fine scallops: the
    heads of gullies on the inner walls); the inner walls cut down from the
    rim (the rim keeps the notches the barrancos cut), steepest at the rim
    and easing into a talus foot round a flat floor; a breach: a notch down
    to near the floor opening into a valley down the outer flank (the
    summit crater's feeds the deepest barranco; a vent opens where its lava
    flow leaves). Always dry (far above the water plane). Returns the
    heights and the craters' footprint (closed hollows to keep)."""
    n = h.shape[0]
    rng = np.random.default_rng([v["seed"], 2])
    off = 0.15 * v["crater_r"]
    craters = [(v["cx"] + off * math.cos(v["crater_tilt"]), v["cy"] + off * math.sin(v["crater_tilt"]),
                v["crater_r"], v["crater_d"], v["breach_th"], 0.3)]
    for c in info["cones"]:
        if c["kind"] == "spatter":
            craters.append((c["x"], c["y"], c["r_rim"], 0.35 * c["H"], c["breach"], 0.1))
        else:
            br = c["breach"] if c["vent"] else rng.uniform(-math.pi, math.pi)
            craters.append((c["x"], c["y"], c["r_rim"] * rng.uniform(0.85, 1.05),
                            0.3 * c["H"] * rng.uniform(0.8, 1.2), br, 0.15 if c["vent"] else 0.6))
    keep = np.zeros(h.shape, bool)
    for cx, cy, rcr, D, tb, bf in craters:
        R = 2.4 * rcr + 3 * px
        y0, y1 = max(0, int((cy - R) / px)), min(n, int((cy + R) / px) + 2)
        x0, x1 = max(0, int((cx - R) / px)), min(n, int((cx + R) / px) + 2)
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64) * px
        th = np.arctan2(Y - cy, X - cx)
        dist = np.hypot(X - cx, Y - cy)
        irr = np.ones_like(th)
        for k in range(2, 9):
            irr += rng.uniform(0.3, 1.0) * 0.1 / k ** 0.8 * np.cos(k * th + rng.uniform(0, 2 * math.pi))
        irr += 0.035 * _ring_sample(_ring_noise(rng, 720, 720 / (math.pi * rng.uniform(10, 18))), th)
        d = dist / irr
        win = h[y0:y1, x0:x1]
        ring = (d >= rcr) & (d < 1.15 * rcr)
        if not ring.any():
            continue
        h_rim = float(np.median(win[ring]))
        zf = h_rim - D
        t = d / rcr
        # rough walls and talus: blocky noise, strongest on the walls
        m = max(win.shape)
        rough = spectral_noise(m, rng, beta=2.4, lmax=max(60.0, 0.4 * rcr) / px, lmin=8.0 / px)[:win.shape[0], :win.shape[1]]
        s_in = zf + D * np.clip((t - 0.45) / 0.55, 0.0, None) ** 1.7 + 0.06 * D * rough * smoothstep(0.2, 0.7, t)
        # the breach: a notch down to bf of the depth, opening into a V-shaped
        # valley down the flank that wanders a little
        db = (th - tb + math.pi) % (2 * math.pi) - math.pi
        along = dist * np.cos(db)
        lat = np.abs(dist * np.sin(db) + 0.15 * rcr * np.sin(along / (0.7 * rcr) + rng.uniform(0, 6.3)))
        wb = 0.06 * rcr + 0.05 * np.maximum(along - rcr, 0.0)
        zbr = zf + bf * D - 0.25 * np.maximum(along - 0.6 * rcr, 0.0)
        s_b = np.where(along > 0.3 * rcr, zbr + 1.0 * np.maximum(lat - wb, 0.0) * (1.0 + 0.25 * rough)
                       + 0.04 * D * rough, np.inf)
        cutz = np.minimum(s_in, s_b)
        # a rounded rim, not a sharp circle
        kk = 0.12 * D
        hh = np.clip(kk - np.abs(win - cutz), 0.0, None) / kk
        new = np.minimum(win, cutz) - hh * hh * kk / 4.0
        keep[y0:y1, x0:x1] |= (new < win - 0.5) & (d < 1.3 * rcr)
        h[y0:y1, x0:x1] = new
    return h, keep


def tombolos(h, ocean, avoid, px, P, seed):
    """Tie up to tombolo_n islets to a bigger island with a tombolo where
    the gap is at most tombolo_len_max: a broad, gently bowed isthmus
    (half-width ~tombolo_isthmus_w at its neck, flaring in concave curves
    where it meets the islands), its crest ~tombolo_h high with low dunes,
    beaches on both sides. Necks that would cut off part of the sea are skipped;
    so are islets inside `avoid` (bool). Returns heights, sea mask, the
    number of isthmuses and their necks' centres (x, y in m)."""
    rng = _rng(seed, 0x70B)
    land = ~ocean
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    if nl < 2:
        return h, ocean, 0, []
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    order = np.argsort(-sizes)
    big = [int(b) for b in order[:3] if sizes[b] * px * px > 4e6] or [int(order[0])]
    # (islets big enough to anchor a neck, and not long thin ridges: those
    # tied on read as long arms and hooks)
    def _elong(i):
        ys_, xs_ = np.nonzero(lab == i)
        if ys_.size < 10:
            return 99.0
        ev = np.linalg.eigvalsh(np.cov(np.vstack([ys_, xs_])))
        return math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))
    cand = [i for i in range(1, nl + 1) if i not in big and P["tombolo_islet_min"] < sizes[i] * px * px < 4e6]
    cand = [i for i in cand if _elong(i) <= P["tombolo_elong_max"]]
    if not cand:
        return h, ocean, 0, []
    bigm = np.isin(lab, big)
    d_big, (iy, ix) = ndimage.distance_transform_edt(~bigm, return_indices=True)
    dmin = np.asarray(ndimage.minimum(d_big, lab, cand)) * px
    pos = ndimage.minimum_position(d_big, lab, cand)
    del d_big
    main_before = _main_water(ocean)
    nb = 0
    necks = []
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
        bow = rng.choice([-1.0, 1.0]) * rng.uniform(0.1, 0.2) * L / px * P["tombolo_bow"]
        # a broad sandy isthmus, a neck of land with room for a town (Phi
        # Phi Don, Ton Sai), never a thin sand bar
        isthmus = True
        w_mid = rng.uniform(1.0, 1.3) * P["tombolo_isthmus_w"]
        flare = P["tombolo_flare"]
        crest_h = P["tombolo_h"] * rng.uniform(0.85, 1.25)
        wmax = w_mid * flare
        # its ends tuck a little into both islands
        a = a - dirv * 0.5 * w_mid / px
        b = b + dirv * 0.5 * w_mid / px
        # the bar: a smooth union of discs along the bowed centre line, its
        # width varying a little; where it meets the shores it flares out in
        # fillets that follow the shore (a closing of bar and land), not in
        # round caps
        tt = np.linspace(0.0, 1.0, 160)
        pts = a[None] + (b - a)[None] * tt[:, None] + nrm[None] * (bow * np.sin(np.pi * tt))[:, None]
        ws = w_mid * (1.0 + 0.15 * np.sin(2 * np.pi * tt * rng.uniform(1.0, 2.0) + rng.uniform(0, 6.3)))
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
        lw = ~ocean[y0:y1, x0:x1]
        bar = zb > 0.0
        U = bar | lw
        rf = (wmax - w_mid) / px + 6.0
        dil = ndimage.distance_transform_edt(~U) <= rf
        fil = (ndimage.distance_transform_edt(dil) > rf) & ~U & (ndimage.distance_transform_edt(~bar) <= rf)
        if fil.any():
            dfb = ndimage.distance_transform_edt(~bar) * px
            zb = np.where(fil, crest_h * (0.45 + 0.4 * np.clip(1.0 - dfb / (rf * px), 0.0, 1.0)), zb)
            zb = np.where(fil | bar, np.maximum(ndimage.gaussian_filter(np.maximum(zb, -1.0), 2.0), zb * bar), zb)
        # low dunes and beach ridges along the neck (its crest a few metres
        # up, beaches on both sides)
        dn_ = spectral_noise(max(zb.shape), rng, beta=2.4, lmax=220 / px, lmin=30 / px)[:zb.shape[0], :zb.shape[1]]
        zb = np.where(zb > 0.0, zb + P["tombolo_dune_h"] * np.clip(dn_, -1.0, 2.0)
                      * np.clip(zb / max(crest_h, 1e-6) - 0.25, 0.0, 1.0), zb)
        # (no new land within isl_edge_keep of the map edges)
        side_n = h.shape[0] - 1
        ke = P["isl_edge_keep"] / px
        if (zb > 0.0).any():
            yb, xb = np.nonzero(zb > 0.0)
            if min((yb + y0).min(), (xb + x0).min(), side_n - (yb + y0).max(), side_n - (xb + x0).max()) < ke:
                continue
        hn = h.copy()
        hn[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1], zb)
        on = ocean & (hn < 0)
        # the sea must stay one body: the bar may not cut a bay off
        if (main_before & ~_main_water(on) & on).any():
            continue
        h, ocean = hn, on
        main_before = _main_water(ocean)
        nb += 1
        necks.append((float(pts[80, 1]) * px, float(pts[80, 0]) * px))
    return h, ocean, nb, necks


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
    depth = X.maximum(depth, harb * P["isl_harbour_depth"] * (1.0 - X.exp(-d / 35.0)))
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
    """Low land near the sea is lowered onto a beach face rising
    beach_slope from 0.25 m at the waterline; higher shores (cliffs,
    headlands) are left alone. The lowering fades out with height (full
    below beach_h0, none from beach_h), so the beach face runs into the
    plain behind it without a step (the surface keeps rising inland)."""
    X = xp.np
    hd = xp.dev(h)
    oc = xp.dev(ocean)
    d = xp.edt(~oc) * PX_FINE
    ramp = 0.25 + P["beach_slope"] * d
    t = X.clip((hd - P["beach_h0"]) / (P["beach_h"] - P["beach_h0"]), 0.0, 1.0)
    lower = X.maximum(hd - X.maximum(ramp, X.minimum(hd, 0.25)), 0.0) * (1.0 - t * t * (3.0 - 2.0 * t))
    return xp.host(X.where(oc, hd, hd - lower))


def fill_land_pits(h, ocean, keep, P):
    """Fill closed depressions on land (a priority flood from the sea with
    a gradient of land_pit_grad towards the outlet); `keep` cells (craters)
    keep their heights. A hollow among steep slopes is not filled flat (a
    round flat pad on a hillside): its floor rises from the outlet at
    land_pit_grad_hill, as a valley head does, never above its
    surroundings."""
    n = h.shape[0]
    hf, _, _ = priority_flood(h.ravel(), ocean.ravel(), n, n, P["land_pit_grad"] * PX_FINE)
    hf = hf.reshape(h.shape)
    out = np.where(ocean, h, hf)
    if keep is not None:
        out = np.where(keep, h, out)
    return _tilt_hollows(out, h, ocean, P)


def _tilt_hollows(out, h, ocean, P):
    """Hollows filled flat (out above the unfilled h) among steep slopes get
    a floor rising from their outlet at land_pit_grad_hill instead, never
    above their surroundings; hollows on low ground stay as filled."""
    n = h.shape[0]
    pit = (out - h > 0.2) & ~ocean
    lab, npit = ndimage.label(pit, structure=np.ones((3, 3)))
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
            continue                                   # a hollow on low ground: filled as it is
        ow = out[y0:y1, x0:x1]
        if float(ow[m].std()) > 0.3:
            continue                                   # not a filled (flat) hollow
        lvl = float(ow[m].min())
        rr = np.where(ring & (hw <= lvl + 1.0))
        if rr[0].size == 0:
            continue
        mk = np.ones(m.shape, bool)
        mk[rr] = False
        dist = ndimage.distance_transform_edt(mk) * PX_FINE
        cap = ndimage.maximum_filter(hw, size=9)
        new = np.minimum(lvl + P["land_pit_grad_hill"] * dist, cap)
        # smoothed (the distance field would leave facets and rays) and
        # given back some of the ground's own grain
        new = ndimage.gaussian_filter(new, 4.0) + 0.5 * (hw - ndimage.gaussian_filter(hw, 3.0))
        ow[m] = np.maximum(ow[m], new[m])
    return out


def soften_steep(h, ocean, keep, P):
    """Before the hard slope cap: where the ground is steeper than
    soften_deg (at ~12 m), its relief round the local mean (~soften_sm m)
    is scaled down (to half at most), crests lowered and hollows raised a
    little (<= soften_raise m), a few times. The cap then trims less: its
    Lipschitz clamp turns over-steep ground into planar faces meeting in
    straight, grid-aligned knife crests. Not inside `keep`."""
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


def _coarse_noise(nc, rng, lmax, lmin):
    dxc = PX_FINE * UPSAMPLE
    return spectral_noise(nc, rng, beta=2.5, lmax=lmax / dxc, lmin=lmin / dxc, pad=1.3)


def keep_channels(h, ocean, px, P):
    """Islands keep a channel of isl_channel_4m from the main island (no
    road bridge across): where another island comes nearer, its tip goes
    under, the land falling gently to the new shore (a sand point), not
    cut off square. Returns heights and sea mask."""
    land = ~ocean
    s = 2
    lab, nl = ndimage.label(land[::s, ::s], structure=np.ones((3, 3)))
    if nl < 2:
        return h, ocean
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    main = lab == int(np.argmax(sz))
    d = ndimage.distance_transform_edt(~main) * px * s
    w = P["isl_channel_4m"]
    near = (lab > 0) & ~main & (d < w + 450.0)
    if not near.any():
        return h, ocean
    dd = ndimage.zoom(d, s, order=1)[:h.shape[0], :h.shape[1]]
    dd = np.pad(dd, ((0, h.shape[0] - dd.shape[0]), (0, h.shape[1] - dd.shape[1])), mode="edge")
    nr = ndimage.zoom(near.astype(np.float32), s, order=0)[:h.shape[0], :h.shape[1]]
    nr = np.pad(nr, ((0, h.shape[0] - nr.shape[0]), (0, h.shape[1] - nr.shape[1])), mode="edge") > 0.5
    cap = np.where(dd < w, -1.0 - 0.03 * (w - dd), 0.06 * (dd - w))
    # (fading out inland: no scarp where the trimmed part meets the hills)
    red = np.maximum(h - cap, 0.0) * np.where(dd < w, 1.0, smoothstep(w + 450.0, w + 120.0, dd))
    out = np.where(nr & land, h - red, h)
    oc = _main_water(out < 0)
    return np.where((out < 0) & ~oc, 0.3, out), oc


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
          & (edge > P["isl_edge_keep"] + 200.0)).astype(np.float32)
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
    R = min(rng.uniform(2.0 * P["isl_hong_r_min"], 2.0 * P["isl_hong_r_max"]),
            max(room - P["isl_hong_terrace"] - P["isl_hong_channel"], room - P["isl_hong_site"] - P["isl_hong_channel"]))
    W = max(R * 1.6, R * 1.3 + 1.4 * P["isl_hong_terrace"]) + 40.0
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
    hr = harm(rng.uniform(0.15, 0.35), 8)
    island = ndimage.binary_fill_holes(r / (R * (1.0 + hr)) + 0.08 * nz < 1.0)
    # the lagoon, off-centre towards the island's thin side
    tl = rng.uniform(-math.pi, math.pi)
    off = rng.uniform(0.1, 0.5) * R
    lx, ly = off * math.cos(tl), off * math.sin(tl)
    Rl = rng.uniform(0.18, 0.42) * R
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
    tn = spectral_noise(k, rng, beta=2.6, lmax=400 / px, lmin=60 / px)[:ny, :nx]
    # (it keeps a channel of isl_hong_channel from the nearest land)
    wt_max = min(P["isl_hong_terrace"], max(room - R - P["isl_hong_channel"], 120.0))
    # (deep over a broad arc: room for a 300 m site clear of the rock and the water)
    wt = (wt_max * np.clip(1.6 * np.cos((th - tt_ + math.pi) % (2 * math.pi) - math.pi) - 0.3, 0.0, 1.0)
          * np.clip(1.0 + 0.12 * tn, 0.75, 1.25))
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
    ok = oc & (d > P["isl_cay_d_min"]) & (d < P["isl_cay_d_max"]) & (edge > P["isl_edge_keep"] + 700.0)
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
        # the reef platform: shallow, with a steep reef wall round it; an
        # irregular outline (lobes, a lagoon-side notch); all of it, cays
        # included, isl_edge_keep clear of the map edges
        a, b = rng.uniform(250.0, 850.0), rng.uniform(150.0, 480.0)
        e_c = min(cxm, side - cxm, cym, side - cym)
        a = min(a, max((e_c - P["isl_edge_keep"]) / 1.45, 200.0))
        b = min(b, a)
        ang = rng.uniform(0, math.pi)
        R = a + 200.0
        y0, y1 = max(0, int((cym - R) / px)), min(n, int((cym + R) / px) + 1)
        x0, x1 = max(0, int((cxm - R) / px)), min(n, int((cxm + R) / px) + 1)
        Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64) * px
        X -= cxm
        Y -= cym
        u = (X * math.cos(ang) + Y * math.sin(ang))
        v = (-X * math.sin(ang) + Y * math.cos(ang))
        th = np.arctan2(v, u)
        m = max(Y.shape)
        pn = spectral_noise(m, rng, beta=2.6, lmax=500 / px, lmin=60 / px)[:Y.shape[0], :Y.shape[1]]
        wob = 1.0 + 0.12 * np.cos(2 * th + rng.uniform(0, 6.3)) + 0.08 * np.cos(3 * th + rng.uniform(0, 6.3))
        e = np.hypot(u / a, v / b) / wob + 0.12 * pn
        win = h[y0:y1, x0:x1]
        plat = -(0.4 + 1.2 * smoothstep(0.0, 0.85, e)) + 0.25 * pn
        wplat = smoothstep(1.15, 0.95, e)
        out = np.where(wplat > 0, np.maximum(win, win + wplat * (plat - win)), win)
        # one to three cays towards its leeward end: wooded sand islands
        # (higher, rounder) or bare sand bars, some trailing a sand spit
        side_ = 1 if rng.random() < 0.5 else -1
        for k in range(int(rng.choice([1, 1, 2, 3]))):
            ca, cb = rng.uniform(40.0, 260.0), rng.uniform(25.0, 120.0)
            off = side_ * rng.uniform(0.1, 0.55) * a
            offv = rng.uniform(-0.4, 0.4) * b
            tilt = rng.uniform(-0.6, 0.6)
            uu = (u - off) * math.cos(tilt) + (v - offv) * math.sin(tilt)
            vv = -(u - off) * math.sin(tilt) + (v - offv) * math.cos(tilt)
            thc = np.arctan2(vv / cb, uu / ca)
            wob_c = 1.0 + 0.15 * np.cos(2 * thc + rng.uniform(0, 6.3)) + 0.1 * np.cos(3 * thc + rng.uniform(0, 6.3))
            ec = np.hypot(uu / ca, vv / cb) / wob_c + 0.15 * pn
            wooded = rng.random() < 0.6
            hc_ = rng.uniform(2.0, 3.5) if wooded else rng.uniform(0.8, 1.5)
            cay = hc_ * np.clip(1.0 - ec ** 2, 0.0, 1.0) ** (0.5 if wooded else 0.9)
            if rng.random() < 0.6:
                # a sand spit trailing downdrift, curving a little
                L = rng.uniform(1.5, 3.5) * ca
                sgn = 1 if rng.random() < 0.5 else -1
                su = sgn * uu - 0.6 * ca
                kb = rng.uniform(-0.25, 0.25)
                # curving (recurved towards its end), never a ruler line
                kb = math.copysign(0.25 + abs(kb), kb)
                bend = kb * su ** 2 / max(L, 1.0)
                # narrowing a little, with a rounded end (no needle tip)
                ws = np.maximum(0.35 * cb * (0.65 + 0.35 * np.clip(1.0 - su / L, 0.0, 1.0)), 14.0)
                bend_l = kb * L
                dl = np.where(su > L, np.hypot(su - L, vv - bend_l), np.abs(vv - bend))
                # (on the reef flat only: no spit out over deep water)
                spit = (0.9 * np.clip(1.0 - (dl / ws) ** 2, 0.0, 1.0) * (su > -0.6 * ca)
                        * smoothstep(0.95, 0.75, e))
                cay = np.maximum(cay, spit)
            out = np.where(cay > 0.0, np.maximum(out, cay), out)
        hn = h.copy()
        hn[y0:y1, x0:x1] = out
        h = hn
    return h, sites


# ---------------------------------------------------------------- the dividing ridge

def _islet_apron(hw, mw, dw, labw, k, org, px, P, rng):
    """A flat apron (a beach-ridge plain on the sheltered side, as the
    layout gives the bigger islets) grown out from a narrow island (window
    heights hw, its mask mw) over the shallowest nearby sea, clear of other
    land and of the map edges: an irregular ellipse along the shore, ~2-3 m
    high, with a beach down to the sea floor. Returns hw, mw."""
    y0, x0, n = org
    ny, nx = hw.shape
    cy, cx = np.unravel_index(int(np.argmax(dw)), dw.shape)
    other = (labw > 0) & (labw != k)
    d_other = ndimage.distance_transform_edt(~other) * px if other.any() else np.full(hw.shape, 1e9)
    Yi, Xi = np.mgrid[0:ny, 0:nx]
    e_map = np.minimum(np.minimum(Yi + y0, n - 1 - (Yi + y0)), np.minimum(Xi + x0, n - 1 - (Xi + x0))) * px
    best = None
    for th in np.linspace(0, 2 * math.pi, 24, endpoint=False):
        uy, ux = math.sin(th), math.cos(th)
        # the shore along this direction, then the sea beyond it
        r = np.arange(0.0, 900.0, px)
        yy = np.clip(np.round(cy + uy * r / px).astype(int), 0, ny - 1)
        xx = np.clip(np.round(cx + ux * r / px).astype(int), 0, nx - 1)
        sea = ~mw[yy, xx] & (hw[yy, xx] < 0)
        if not sea.any():
            continue
        i0 = int(np.argmax(sea))
        seg = slice(i0, min(i0 + int(320.0 / px), r.size))
        if (d_other[yy[seg], xx[seg]] < P["pad_apron_gap"]).any() or (e_map[yy[seg], xx[seg]] < P["isl_edge_keep"] + 250.0).any():
            continue
        depth = float(np.mean(hw[yy[seg], xx[seg]]))
        if best is None or depth > best[0]:
            best = (depth, th, yy[i0], xx[i0])
    if best is None:
        return hw, mw
    _, th, sy, sx = best
    uy, ux = math.sin(th), math.cos(th)
    ay, ax = sy + uy * 70.0 / px, sx + ux * 70.0 / px
    u = ((Yi - ay) * uy + (Xi - ax) * ux) * px            # across the shore (seawards)
    v = (-(Yi - ay) * ux + (Xi - ax) * uy) * px           # along it
    pn = spectral_noise(max(ny, nx), rng, beta=2.5, lmax=250 / px, lmin=40 / px)[:ny, :nx]
    dn = spectral_noise(max(ny, nx), rng, beta=2.2, lmax=120 / px, lmin=24 / px)[:ny, :nx]
    # a cuspate foreland: widest along the old shore, narrowing to a blunt
    # point seawards, with low dunes and beach ridges (vegetated, not one
    # bare sand flat)
    un = np.clip(u / P["pad_apron_w"], 0.0, 1.0)
    e = np.maximum(np.abs(v) / (P["pad_apron_l"] * (1.0 - 0.65 * un)), np.abs(u) / P["pad_apron_w"]) + 0.1 * pn
    z = np.where(e < 1.0, 2.0 + 2.5 * (1.0 - e * e) + 1.2 * np.clip(dn, -1.0, 1.5) * (1.0 - e),
                 2.0 - 25.0 * (e - 1.0))
    ok = (d_other >= P["pad_apron_gap"]) & (e_map >= P["isl_edge_keep"] + 50.0)
    hw = np.where(ok & (z > hw), z, hw)
    lab2, _ = ndimage.label(hw >= 0, structure=np.ones((3, 3)))
    mw = np.isin(lab2, np.unique(lab2[mw])) & (lab2 > 0)
    return hw, mw


def islet_pads(h, ocean, exclude, px, P, seed):
    """Every island other than the main one gets a site for a village or an
    industry: a compact, nearly flat terrace (a raised beach / marine bench)
    on its flank, pad_r across at least (lobed outline, never narrower),
    whose edge keeps pad_shore from the water and whose height lets a gentle
    ramp (<= pad_ramp) reach the shore: the bench is cut into the hillside
    behind it (a steep riser, like an old sea cliff) and filled up over low
    ground in front, tilted slightly seawards. It goes where the island is
    already lowest and flattest and opens to the sea (a coastal bench, not
    a scoop ringed by hills); islands that already have such flat land
    (mean slope within 150 m of a point <= pad_ok) keep it; islands too
    narrow for one (from pad_apron_area) first grow a flat apron over the
    shallowest sea beside them (_islet_apron). Returns the heights and the
    pads (centre in pixels, radius, height, island area, built or natural)."""
    out = h.copy()
    land = ~ocean
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    if nl < 2:
        return out, []
    sizes = np.bincount(lab.ravel())[1:]
    main = int(np.argmax(sizes)) + 1
    rng = _rng(seed, 0x9AD)
    sub = 4
    pads = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        k = i + 1
        area = sizes[i] * px * px
        if k == main or area < P["pad_min_area"]:
            continue
        mg = 120
        y0, y1 = max(0, sl[0].start - mg), min(h.shape[0], sl[0].stop + mg)
        x0, x1 = max(0, sl[1].start - mg), min(h.shape[1], sl[1].stop + mg)
        mw = lab[y0:y1, x0:x1] == k
        if exclude is not None and (exclude[y0:y1, x0:x1] & mw).any():
            continue
        hw = out[y0:y1, x0:x1]
        dw = ndimage.distance_transform_edt(mw) * px
        if area >= P["pad_apron_area"] and dw.max() < P["pad_r"] + P["pad_shore"] + 10.0:
            # too narrow for a site: a lee-side apron (a raised beach plain)
            # grows out over the shallowest sea next to it
            hw, mw = _islet_apron(hw, mw, dw, lab[y0:y1, x0:x1], k, (y0, x0, h.shape[0]), px, P, rng)
            out[y0:y1, x0:x1] = hw
            dw = ndimage.distance_transform_edt(mw) * px
        # (a site open to the sea; where the island has none, it first grows a
        # flat apron on its lee side, and the site goes there)
        skip, apron_done = False, False
        for attempt in range(2):
            Rp = P["pad_r"]
            shore = P["pad_shore"]
            if apron_done:
                # (on the apron: a bench near the beach)
                Rp, shore = P["pad_r_min"] + 20.0, P["pad_shore_min"]
            if dw.max() < Rp + shore:
                # a narrow island: the bench nearer the water (down to a beach's
                # width) before it gets smaller
                shore = max(P["pad_shore_min"], min(shore, float(dw.max()) - P["pad_r_min"]))
                Rp = min(Rp, float(dw.max()) - shore)
                if Rp < P["pad_r_min"]:
                    skip = True
                    break
            # on a 16 m grid: mean height, its spread and the mean slope round each candidate
            hs, ms, ds = hw[::sub, ::sub], mw[::sub, ::sub], dw[::sub, ::sub]
            gy, gx = np.gradient(hw, px)
            sls = np.hypot(gx, gy)[::sub, ::sub]
            del gy, gx
            yy, xx = np.mgrid[-12:13, -12:13] * px * sub
            disc150 = (np.hypot(yy, xx) <= 150.0).astype(np.float64)
            kr = int(Rp / (px * sub))
            yy, xx = np.mgrid[-kr:kr + 1, -kr:kr + 1] * px * sub
            discR = (np.hypot(yy, xx) <= Rp).astype(np.float64)
            msf = ms.astype(np.float64)
            cnt = ndimage.convolve(msf, discR, mode="constant")
            mean = ndimage.convolve(np.where(ms, hs, 0.0), discR, mode="constant") / np.maximum(cnt, 1.0)
            mean2 = ndimage.convolve(np.where(ms, hs * hs, 0.0), discR, mode="constant") / np.maximum(cnt, 1.0)
            sd = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
            sl150 = ndimage.convolve(np.where(ms, sls, 0.0), disc150, mode="constant") / \
                np.maximum(ndimage.convolve(msf, disc150, mode="constant"), 1.0)
            # a natural flat counts if it is high enough for a quarry or the like
            # (pad_z_min) where the island is high enough to have one
            z_need = P["pad_z_min"] if float(hs[ms].max()) >= 3.0 * P["pad_z_min"] else 0.5
            ok = ms & (ds >= 150.0 + shore) & (mean >= z_need)
            if ok.any() and float(np.where(ok, sl150, np.inf).min()) <= P["pad_ok"]:
                j = int(np.argmin(np.where(ok, sl150, np.inf)))
                cy, cx = divmod(j, ms.shape[1])
                pads.append(dict(y=(cy * sub + y0), x=(cx * sub + x0), r=150.0, z=float(hs[cy, cx]),
                                 km2=area / 1e6, built=False))
                skip = True
                break
            ok = ms & (ds >= Rp + shore)
            if not ok.any():
                # (the 16 m grid misses the island's widest point by a little)
                Rp = min(Rp, float(ds[ms].max()) - shore)
                ok = ms & (ds >= Rp + shore - 1e-6)
                if Rp < P["pad_r_min"] or not ok.any():
                    skip = True
                    break
            # (no knob or hill spur reaching into the bench: it would be cut into
            # a crater-like riser)
            kr2 = int((Rp + 100.0) / (px * sub))
            yy2, xx2 = np.mgrid[-kr2:kr2 + 1, -kr2:kr2 + 1]
            knob = ndimage.maximum_filter(np.where(ms, hs, 0.0), footprint=np.hypot(yy2, xx2) <= kr2) - mean
            # (nor a hollow ringed by hills: the bench would read as a crater
            # floor; it must open towards the sea): the ring round it no higher
            # on average than the bench
            kr3 = int((Rp + 220.0) / (px * sub))
            yy3, xx3 = np.mgrid[-kr3:kr3 + 1, -kr3:kr3 + 1]
            ring = ((np.hypot(yy3, xx3) <= kr3) & (np.hypot(yy3, xx3) > kr + 2)).astype(np.float64)
            ring_mean = ndimage.convolve(np.where(ms, hs, 0.0), ring, mode="constant") / ring.sum()
            # (and open to the sea: a bench on the coast, not a scoop in the
            # island's middle) - the sea's share of the ring
            sea_ring = ndimage.convolve((~ms).astype(np.float64), ring, mode="constant", cval=1.0) / ring.sum()
            cost = (sd + 0.05 * mean + 20.0 * sl150 + 0.4 * knob + 2.0 * np.maximum(ring_mean - mean, 0.0)
                    + 0.3 * np.maximum(z_need - mean, 0.0) + 80.0 * np.maximum(0.25 - sea_ring, 0.0))
            # (open: from the bench, low ground leads down to the water in a
            # good share of directions - a bowl ringed by hills has none)
            ang = np.linspace(0.0, 2 * math.pi, 24, endpoint=False)
            rr = np.arange(1.0, 600.0 / (px * sub))
            ry = np.outer(np.sin(ang), rr)
            rx = np.outer(np.cos(ang), rr)
            hi_frac = np.ones(ms.shape)
            for cy_, cx_ in zip(*np.nonzero(ok)):
                yy_ = np.clip(np.round(cy_ + ry).astype(int), 0, ms.shape[0] - 1)
                xx_ = np.clip(np.round(cx_ + rx).astype(int), 0, ms.shape[1] - 1)
                wet = ~ms[yy_, xx_]
                high = ms[yy_, xx_] & (hs[yy_, xx_] > mean[cy_, cx_] + 8.0)
                first_wet = np.where(wet.any(axis=1), wet.argmax(axis=1), rr.size)
                first_high = np.where(high.any(axis=1), high.argmax(axis=1), rr.size)
                hi_frac[cy_, cx_] = 1.0 - float(np.mean(first_wet < first_high))
            ok_open = ok & (sea_ring >= P["pad_open"]) & (hi_frac <= P["pad_ring_hi"])
            if not ok_open.any() and apron_done:
                ok_open = ok & (sea_ring >= P["pad_open"])
            if ok_open.any():
                ok = ok_open
            if ok_open.any() or apron_done or area < P["pad_apron_area"]:
                break
            hw, mw = _islet_apron(hw, mw, dw, lab[y0:y1, x0:x1], k, (y0, x0, h.shape[0]), px, P, rng)
            out[y0:y1, x0:x1] = hw
            dw = ndimage.distance_transform_edt(mw) * px
            apron_done = True
        if skip:
            continue
        j = int(np.argmin(np.where(ok, cost, np.inf)))
        cy, cx = divmod(j, ms.shape[1])
        cy, cx = cy * sub, cx * sub
        dwc = float(dw[cy, cx])
        Y, X = np.mgrid[0:hw.shape[0], 0:hw.shape[1]].astype(np.float64)
        dy, dx = (Y - cy) * px, (X - cx) * px
        d = np.hypot(dy, dx)
        th = np.arctan2(dy, dx)
        # an irregular core (several lobes and a noisy edge, never a disc) ...
        pn_ = spectral_noise(max(hw.shape), rng, beta=2.4, lmax=220 / px, lmin=40 / px)[:hw.shape[0], :hw.shape[1]]
        lob = (0.35 * (0.5 + 0.5 * np.cos(2 * th + rng.uniform(0, 2 * math.pi)))
               + 0.22 * (0.5 + 0.5 * np.cos(3 * th + rng.uniform(0, 2 * math.pi)))
               + 0.12 * (0.5 + 0.5 * np.cos(5 * th + rng.uniform(0, 2 * math.pi)))
               + 0.18 * np.clip(pn_ + 0.5, 0.0, None))
        # ... drawn out along the contours (a bench along the hillside, not a
        # round scoop into it): longer along the shore than across it
        gdy, gdx = np.gradient(ndimage.gaussian_filter(dw, 60.0 / px))
        gl = math.hypot(float(gdy[cy, cx]), float(gdx[cy, cx]))
        uy, ux = (float(gdy[cy, cx]) / gl, float(gdx[cy, cx]) / gl) if gl > 1e-6 else (1.0, 0.0)
        del gdy, gdx
        d_e = np.hypot((-dy * ux + dx * uy) / P["pad_along"], (dy * uy + dx * ux) / P["pad_across"])
        de = d_e / (1.0 + lob)
        z_hi = P["pad_ramp"] * (dwc - Rp) + 1.0
        z_lo = min(z_need, z_hi) if z_need > 1.0 else 2.0
        z_p = float(np.clip(np.median(hw[mw & (d <= Rp)]), z_lo, max(z_hi, z_lo)))
        # (the lobes reach out only over ground not much above the bench: they
        # do not bite into the hills)
        inner = mw & ((d_e <= 0.9 * Rp) | ((de <= Rp) & (hw <= z_p + P["pad_spread_h"])))
        # ... tilted seawards, a faint swell, spreading along the ground at
        # about its height (the bench follows the contours: it stops against
        # the hill and runs out along shoulders and low ground), never
        # nearer the water than pad_shore
        sw = spectral_noise(max(hw.shape), rng, beta=2.5, lmax=200 / px, lmin=40 / px)[:hw.shape[0], :hw.shape[1]]
        surf = z_p + P["pad_tilt"] * (dw - dwc) + 0.25 * sw
        ext = mw & (d <= 1.8 * Rp) & (hw <= surf + P["pad_spread_h"]) & (dw >= shore)
        lab_e, _ = ndimage.label(ext | inner)
        reg = np.isin(lab_e, np.unique(lab_e[inner])) & (lab_e > 0)
        reg = (ndimage.gaussian_filter(reg.astype(np.float64), 30.0 / px) > 0.5) | inner
        # the riser: as wide as its height needs (<= ~30 deg), its foot
        # wandering (spurs reach out, hollows cut back), a concave foot and a
        # convex top; it keeps the hillside's own spurs, hollows and grain,
        # so it reads as the hill's lower slope, not a smooth scoop
        cut_l = ndimage.gaussian_filter(np.maximum(hw - surf, 0.0), 6.0)
        blend = np.maximum(P["pad_blend"], 3.0 * cut_l)
        en = spectral_noise(max(hw.shape), rng, beta=2.6, lmax=260 / px, lmin=30 / px)[:hw.shape[0], :hw.shape[1]]
        t = np.clip(ndimage.distance_transform_edt(~reg) * px / (blend * np.clip(1.0 + 0.55 * en, 0.35, 1.9)),
                    0.0, 1.0)
        t = np.where(reg, 0.0, ndimage.gaussian_filter(t, 4.0))     # no facet lines from the distance field
        # fill side: a straight ramp down to the natural ground; cut side:
        # a riser steepest midway
        w0 = np.where(hw < surf, t, t * t * (3.0 - 2.0 * t))
        relief = hw - ndimage.gaussian_filter(hw, 10.0)
        disc = np.hypot(Y - cy, X - cx) * px <= 150.0
        # the bench keeps part of the ground's own relief (no dead-flat disc):
        # as much as still leaves it <= pad_slope within 150 m
        for keep in (P["pad_keep"], 0.5 * P["pad_keep"], 0.2 * P["pad_keep"], 0.0):
            w = keep + (1.0 - keep) * w0
            new = surf + (hw - surf) * w + 0.7 * relief * (1.0 - w) * np.sqrt(t) * (hw > surf)
            # a beach face to the water, no wall: near the shore the terrace or
            # its ramp is no higher than a gentle rise from the waterline allows
            new = np.minimum(new, np.maximum(hw, 0.4 + P["pad_beach"] * dw))
            new = np.where(mw, np.maximum(new, np.minimum(hw, 0.4)), hw)
            gy, gx = np.gradient(new, px)
            if float(ndimage.uniform_filter(np.hypot(gx, gy), 5)[disc & mw].mean()) <= P["pad_slope"]:
                break
        out[y0:y1, x0:x1] = new
        pads.append(dict(y=cy + y0, x=cx + x0, r=Rp, z=z_p, km2=area / 1e6, built=True))
    return out, pads


def plateau_report(h, ocean, info, px):
    """The plateau island on the final heights (its own land, not islets
    tied to it): area, top, the share of it above 1/2 and 2/3 of the top,
    and the median slope there."""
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
    # access: the least grade at which a winding road climbs from the shore
    # (land under 5 m) to the top's site (8 m data)
    acc = None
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
    return {"km2": round(float(m.sum()) * (px * s) ** 2 / 1e6, 1), "top_m": round(top), "access_pct": acc,
            "above_half": round(float((hh[m] > top / 2.0).mean()), 2),
            "above_two_thirds": round(float(hi.sum() / m.sum()), 2),
            "slope_top_median_pct": round(float(np.median(sl[hi])) * 100, 1) if hi.any() else None}


def pad_report(h, ocean, pads, px):
    """Each pad on the final heights: mean slope within 150 m of its
    centre, its distance from the water, height and the island's area."""
    out = []
    n = h.shape[0]
    half = (n - 1) * px / 2
    dwat = None
    for p in pads:
        r = int(150.0 / px)
        y0, y1, x0, x1 = max(0, p["y"] - r), min(n, p["y"] + r + 1), max(0, p["x"] - r), min(n, p["x"] + r + 1)
        win = h[y0:y1, x0:x1]
        gy, gx = np.gradient(win, px)
        Y, X = np.mgrid[y0:y1, x0:x1]
        disc = np.hypot(Y - p["y"], X - p["x"]) * px <= 150.0
        if dwat is None:
            dwat = ndimage.distance_transform_edt(~ocean[::4, ::4]) * px * 4
        out.append({"xy_m": [round(p["x"] * px - half), round(half - p["y"] * px)],
                    "island_km2": round(p["km2"], 2), "built": p["built"],
                    "radius_m": round(p["r"]), "height_m": round(float(h[p["y"], p["x"]]), 1),
                    "slope150_pct": round(float(np.hypot(gx, gy)[disc].mean()) * 100, 1),
                    "water_m": round(float(dwat[p["y"] // 4, p["x"] // 4]))})
    return out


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
    # the plain's own relief (no featureless sheet): a piedmont rising
    # 1-3 % in the first few hundred metres from the hill foot (coalesced
    # fans), and broad swells
    sw = spectral_noise(nc, rng, beta=2.8, lmax=2500 / dxc, lmin=900 / dxc, pad=1.3)
    sw /= float(sw.std()) + 1e-9
    fill = (fill + P["piedmont_h"] * np.exp(-d_h / P["piedmont_l"]) * smoothstep(100.0, 700.0, d)
            + P["plain_swell_c"] * sw * smoothstep(150.0, 800.0, d))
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
    # the islets: plains only as aprons along their shores; a hollow inside
    # one (ringed by its hills) is not filled into a flat oval
    sat_in = zones["sat_land"] & ~zones["main_land"] & land & (d > P["sat_fill_d"])
    out = np.where(sat_in, hc, out)
    # closed hollows (a basin behind a narrow outlet) fill with a gentle
    # slope towards their outlet, never as a dead-flat pond
    # (in the hills a hollow is left for the 4 m stage, which fills it as a
    # valley head rising from its outlet, not as a flat disc)
    of, _, _ = priority_flood(np.ascontiguousarray(out).ravel(), ocean_c.ravel(), nc, nc, P["fill_pond_grad"] * dxc)
    out = np.where(land & (s < 0.5) & ~sat_in, of.reshape(out.shape), out)
    # shallow dry channels across the plain, from the valley mouths to the
    # sea: broad swales ~1 m deep, shallowing out to the beach (never below the sea, no
    # closed hollow: the bed keeps falling seawards)
    out = _plain_channels(out, ocean_c, land & (s < 0.5), d, dxc, P)
    # knolls get gullies like any hill; the plain itself none
    w = np.where(land, np.where(out > fill + 2.0, np.minimum(1.0 - s, 0.3), 1.0 - s), 0.0)
    w = np.where(sat_in, 0.0, w)
    return out, w


@njit(cache=True)
def _bed_fall(o, rcv, order, mask):
    """From the sea up (flood order): a masked cell stands at least 1 mm
    above its receiver (no closed hollow)."""
    for j in range(order.size):
        c = order[j]
        rc = rcv[c]
        if mask[c] and rc != c and o[c] < o[rc] + 1e-3:
            o[c] = o[rc] + 1e-3


def _plain_channels(h, ocean_c, plain, d_sea, dxc, P):
    """Carve shallow dry stream channels into the plain where the drainage
    crossing it gathers at least plain_ch_a (m^2): depth plain_ch_d0 +
    plain_ch_dk sqrt(A km^2) (at most plain_ch_d_max), a broad swale with
    gentle banks, fading out over the last few hundred metres to the shore,
    its bed made to fall all the way to the sea."""
    ny, nx = h.shape
    hf, order, _ = priority_flood(h.ravel(), ocean_c.ravel(), ny, nx, 1e-4)
    rcv, _, A = flow_routing(hf, ocean_c.ravel(), order, ny, nx, dxc)
    A = A.reshape(h.shape)
    ch = plain & (A >= P["plain_ch_a"])
    if not ch.any():
        return h
    dep = np.minimum(P["plain_ch_d0"] + P["plain_ch_dk"] * np.sqrt(A / 1e6), P["plain_ch_d_max"])
    dep = np.where(ch, dep * smoothstep(60.0, 450.0, d_sea), 0.0)
    # a broad, shallow swale (40-80 m wide, banks of a few per cent), never
    # deeper than its line
    cut = np.minimum(ndimage.gaussian_filter(dep, 2.2) * 5.5, ndimage.maximum_filter(dep, 9))
    out = np.where(plain, h - cut, h)
    # the bed falls all the way to the sea (downstream order: a cell is no
    # higher than allowed by its receiver ... processed from the sea up)
    o = np.ascontiguousarray(out, dtype=np.float64).ravel().copy()
    _bed_fall(o, rcv, order, (plain & ~ocean_c).ravel())
    out = o.reshape(h.shape)
    return np.where(ocean_c, h, np.maximum(out, np.minimum(h, 0.4)))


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
    # in a few clusters (a hill group standing out of the plain), so the
    # plains keep broad flats between them
    ncl = max(1, int(round(n / P["knoll_cluster"])))
    centres = [divmod(int(c), nx) for c in rng.choice(cells, size=min(ncl, cells.size), replace=False)]
    for c in rng.choice(cells, size=min(n * 12, cells.size), replace=False):
        if len(placed) >= n:
            break
        y, x = divmod(int(c), nx)
        if min(math.hypot(y - cy_, x - cx_) for cy_, cx_ in centres) * dxc > P["knoll_cluster_r"]:
            continue
        if any(math.hypot(y - py, x - px_) * dxc < 450.0 for py, px_ in placed):
            continue
        placed.append((y, x))
        Hk = rng.uniform(P["knoll_h_min"], P["knoll_h_max"])
        # broad and rounded (6-9 deg flanks), or a steeper rocky inselberg
        rocky = rng.random() < P["knoll_rocky"]
        R = max(Hk / (rng.uniform(0.22, 0.32) if rocky else rng.uniform(0.1, 0.16)), 90.0 if rocky else 160.0)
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


@njit(cache=True)
def _grade_label(H, g, dx):
    """Components of the cells H >= 0 joined by 8-neighbour steps that climb
    or fall at most g (m/m): where a road may wind without a steeper step."""
    ny, nx = H.shape
    lab = np.zeros((ny, nx), np.int32)
    q = np.empty(ny * nx, np.int64)
    k = 0
    for i0 in range(ny):
        for j0 in range(nx):
            if lab[i0, j0] != 0 or H[i0, j0] < 0:
                continue
            k += 1
            lab[i0, j0] = k
            n = 0
            q[n] = i0 * nx + j0
            n += 1
            hd = 0
            while hd < n:
                c = q[hd]
                hd += 1
                y = c // nx
                x = c - y * nx
                for dy in (-1, 0, 1):
                    for dxx in (-1, 0, 1):
                        if dy == 0 and dxx == 0:
                            continue
                        yy = y + dy
                        xx = x + dxx
                        if yy < 0 or yy >= ny or xx < 0 or xx >= nx or lab[yy, xx] != 0 or H[yy, xx] < 0:
                            continue
                        L = dx * (1.4142 if dy != 0 and dxx != 0 else 1.0)
                        if abs(H[yy, xx] - H[y, x]) <= g * L:
                            lab[yy, xx] = k
                            q[n] = yy * nx + xx
                            n += 1
    return lab


def _lowland_parts(H, main, block, dx, g, low_h):
    """The main island's lowland (under low_h) in the parts a road at <= g
    joins with `block` blocked: labels, lowland mask and the parts' shares
    of the lowland, largest first [(label, share)]."""
    Hm = np.where(main & ~block, H, -1.0)
    lab = _grade_label(Hm, g, dx)
    low = main & (H < low_h) & ~block
    c = np.bincount(lab[low].ravel(), minlength=int(lab.max()) + 1).astype(np.float64)
    c[0] = 0.0
    tot = max(float(c.sum()), 1.0)
    order = np.argsort(c)[::-1]
    return lab, low, [(int(i), c[i] / tot) for i in order[:6] if c[i] > 0]


def _cut_off(parts, minor):
    """The first part after the largest holding at least `minor` of the
    lowland (a plain the road network cannot reach), or None."""
    for lab_, q in parts[1:]:
        if q >= minor:
            return lab_
    return None


def _crest_block(shape, zones, dx, H, w=1000.0, h_min=100.0):
    """The ridge's crest zone on a grid of spacing dx (heights H): within w
    (m) of the ridge line, over its whole length, where the ground stands
    above h_min. A way round goes past it (through a gap where the ridge
    drops, or along a shore below its end), not over it."""
    rd = zones["ridge"]
    nc = zones["d_sp"].shape[0]
    if shape[0] != nc:
        s = (nc - 1) / max(shape[0] - 1, 1)
        iy = np.clip(np.round(np.arange(shape[0]) * s).astype(int), 0, nc - 1)
        d_sp = zones["d_sp"][np.ix_(iy, iy)]
    else:
        d_sp = zones["d_sp"]
    a = _axial(shape, zones["main"], dx)
    span = (a > -rd["lo_m"] - 0.15 * rd["L_lo"]) & (a < rd["hi_m"] + 0.15 * rd["L_hi"])
    return (np.abs(d_sp) < w) & span & (H > h_min)


def round_report(h, ocean, zones, dxc, minor=0.05):
    """The way round the ridge on the final heights, as a road sees it:
    8 m grid (the 4 m heights averaged, lightly smoothed: one noisy pixel
    does not decide), the crest zone blocked (_crest_block: the ridge above
    100 m); the least
    grade (8-neighbour steps, winding allowed) at which the main island's
    lowland (under 30 m) is one part: the largest holds at least 70 % of it
    and no other `minor` (small pocket coves between spurs do not count;
    they show in the parts' shares at 8 %)."""
    n = h.shape[0]
    m = (n - 1) // 2
    H = h[:2 * m, :2 * m].reshape(m, 2, m, 2).mean(axis=(1, 3))
    land = H >= 0
    H = np.where(land, np.maximum(ndimage.gaussian_filter(H, 1.0), 0.0), -1.0)
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    main = lab == int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
    block = _crest_block(H.shape, zones, 2 * PX_FINE, H)

    def parts(g):
        return _lowland_parts(H, main, block, 2 * PX_FINE, g, 30.0)[2]

    def one(ps):
        return bool(ps) and ps[0][1] >= 0.7 and _cut_off(ps, minor) is None
    out = {"round_grade_pct": None, "round_parts_8pct": [round(float(q), 3) for _, q in parts(0.08)[:3]]}
    # (scanned upwards, then refined: a cut-off part can grow past `minor`
    # by merging with pockets before it joins the rest, so the test is not
    # monotone in the grade)
    prev = 0.005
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


def _coastal_plain(hc, ocean_c, main, block, C1, C2, dxc, P, rng, avoid=None):
    """Join two parts of the lowland with a strand plain built out into the
    sea (beach ridges, a prograded coastal plain): the cheapest way between
    them along the shore (the crest zone avoided) picks the stretch of coast; along it
    the shallow sea within terrace_w of the shore (an uneven edge, tapering
    out beyond the stretch's ends, clear of other islands) becomes a plain
    rising gently inland from the beach (terrace_z0 + terrace_rise *
    distance from the new shore), coves behind raised to it. The hills keep
    their own spurs and toes, which now end on the plain. Returns heights,
    the plain's weight and the new land."""
    trav = main & ~block
    d_sea = ndimage.distance_transform_edt(~ocean_c) * dxc
    cost = np.maximum(hc - 4.0, 0.0) + 0.02 * np.maximum(d_sea - 150.0, 0.0)
    ok = False
    for tr in ((trav & ~avoid, trav) if avoid is not None else (trav,)):
        src = np.flatnonzero((C1 & tr).ravel()).astype(np.int64)
        if src.size == 0:
            continue
        g = sea_geodesic(tr, cost, src, dxc, 6.0)
        gb = np.where(C2 & tr, g, np.inf)
        k = int(np.argmin(gb))
        if np.isfinite(gb.flat[k]):
            ok = True
            break
    if not ok:
        return hc, np.zeros(hc.shape), np.zeros(hc.shape, bool)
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
    on = np.ones(hc.shape, bool)
    on[path[:, 0], path[:, 1]] = False
    dist = ndimage.distance_transform_edt(on) * dxc
    nz = spectral_noise(ny, rng, beta=2.6, lmax=900 / dxc, lmin=150 / dxc, pad=1.3)
    nz2 = spectral_noise(ny, rng, beta=2.4, lmax=700 / dxc, lmin=120 / dxc, pad=1.3)
    # (its width varies: no even ribbon along the hill front)
    D = P["terrace_w"] * np.clip(1.0 + 0.4 * nz, 0.75, 1.7)
    # along the coast: the stretch the path follows, tapering out beyond its ends
    s = np.clip((P["terrace_w"] + 700.0 - dist) / 500.0, 0.0, 1.0)
    s = s * s * (3.0 - 2.0 * s)
    d_main = ndimage.distance_transform_edt(~main) * dxc
    other = ~ocean_c & ~main
    d_other = ndimage.distance_transform_edt(~other) * dxc if other.any() else np.full(hc.shape, 1e9)
    side = (ny - 1) * dxc
    yy, xx = np.mgrid[0:ny, 0:nx] * dxc
    edge = np.minimum(np.minimum(xx, side - xx), np.minimum(yy, side - yy))
    grow = ocean_c & (d_main < D * s) & (d_other > P["terrace_gap"]) & (edge > P["isl_edge_keep"] + 80.0)
    # a smooth outline, attached to the island
    grow = (ndimage.gaussian_filter(grow.astype(np.float64), 1.5) > 0.5) & ocean_c & (d_other > P["terrace_gap"])
    lab_g, _ = ndimage.label(grow | main, structure=np.ones((3, 3)))
    keep = np.unique(lab_g[main])
    grow &= np.isin(lab_g, keep[keep > 0])
    if not grow.any():
        return hc, np.zeros(hc.shape), grow
    ocean_n = ocean_c & ~grow
    d_new = ndimage.distance_transform_edt(~ocean_n) * dxc
    zp = np.clip(P["terrace_z0"] + P["terrace_rise"] * d_new + 0.6 * nz2, 1.2, P["terrace_h"])
    # beach ridges and swales parallel to the shore, lower inland (older)
    lam = P["terrace_ridge_l"]
    zp = zp + (P["terrace_ridge_h"] * np.exp(-d_new / 350.0)
               * np.cos(2.0 * math.pi * d_new / lam + 1.5 * nz2) * smoothstep(20.0, 60.0, d_new))
    new = np.where(grow, zp, hc)
    # coves and low ground just behind the old shore raised to the plain
    behind = main & (s > 0.3) & (d_new < D + 200.0)
    new = np.where(behind & (hc < zp), zp, new)
    # the old sea cliff's foot: a concave apron (colluvium) between the
    # spurs, no abrupt contour bundle
    dd, (iy_, ix_) = ndimage.distance_transform_edt(~grow, return_indices=True)
    dd = dd * dxc
    apron = new[iy_, ix_] + dd * dd / (2.0 * P["terrace_foot_r"])
    # (only on the hills' toes: the coves raised to the plain stay low)
    toe = main & ~grow & (hc > new[iy_, ix_] + 2.0) & (dd < P["terrace_foot_w"])
    new = np.where(toe & (new < apron), apron, new)
    del dd, iy_, ix_, apron
    wt = np.where(grow | (behind & (hc < zp + 1.0)), 1.0, 0.0) * smoothstep(0.2, 0.6, s)
    return new, wt, grow


def ensure_route_round(hc0, ocean_c, zones, dxc, P, seed, w):
    """The way round the ridge must exist: with the crest zone blocked
    (_crest_block), a road at <= round_grade_c (8-neighbour steps, winding
    allowed) must join the main island's lowland into one part (no other
    part holds round_minor of it). Where a plain stays cut off (spurs
    reaching the sea between it and the rest), it is joined to the largest
    part by a strand plain built out along the coast (_coastal_plain),
    round the ridge's open end where the way leads across the ridge line,
    up to round_terraces times. Returns heights, plain weight, the number of
    plains built and the sea mask (smaller by the new plains)."""
    hc, w = alluvial_fill(hc0, ocean_c, zones, dxc, P, seed)
    land = ~ocean_c
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    if nl == 0:
        return hc, w, 0, ocean_c
    main = lab == int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
    block = _crest_block(hc.shape, zones, dxc, hc)
    rng = _rng(seed, 0x7E2)
    # round the open end of the ridge: keep off the ridge line's closed half
    rd = zones["ridge"]
    avoid = None
    if bool(rd["ends"][0]) != bool(rd["ends"][1]):
        a = _axial(hc.shape, zones["main"], dxc)
        sgn = 1.0 if rd["ends"][0] else -1.0
        avoid = (sgn * (a - 0.5 * (rd["lo_m"] + rd["hi_m"])) > 0) & (np.abs(zones["d_sp"]) < P["round_avoid_w"])
    for k in range(P["round_terraces"] + 1):
        H = np.where(land, ndimage.gaussian_filter(hc, 0.7), -1.0)
        labg, low, parts = _lowland_parts(H, main, block, dxc, P["round_grade_c"], 30.0)
        sb = _cut_off(parts, P["round_minor"])
        if sb is None or k == P["round_terraces"]:
            return hc, w, k, ocean_c
        C1 = (labg == parts[0][0]) & low
        C2 = (labg == sb) & low
        hc, wt, grow = _coastal_plain(hc, ocean_c, main, block, C1, C2, dxc, P, rng, avoid)
        w = np.maximum(w, wt)
        ocean_c = ocean_c & ~grow
        main = main | grow
        land = ~ocean_c
        ys, xs = np.nonzero(wt > 0.5)
        if ys.size:
            zones.setdefault("terraces", []).append((float(xs.mean()) * dxc, float(ys.mean()) * dxc))
    return hc, w, P["round_terraces"], ocean_c


def _raise_relief_zoned(hc, order, rcv, A, zones, keep, P):
    """The relief raise (pipeline.raise_relief: height above the drainage
    network times k), with k varying across the ridge: relief_k_mtn on its
    core (zone mtn), relief_k_near on its flanks, relief_k_hill out in the
    hill country (lower: a belt of rolling foothills between the ridge and
    the plains). Valley floors, plains and `keep` stay."""
    hd = hand(hc.ravel(), order, rcv, A.ravel(), P["relief_a_ch"]).reshape(hc.shape)
    near = smoothstep(P["relief_near_lo"], P["relief_near_hi"], zones["spine"])
    k_out = P["relief_k_hill"] + (P["relief_k_near"] - P["relief_k_hill"]) * near
    kk = k_out + (P["relief_k_mtn"] - k_out) * zones["mtn"]
    kk = np.where(keep, 1.0, kk)
    hc = hc + (kk - 1.0) * np.maximum(hd, 0.0)
    log(f"relief raised above the drainage: max {hc.max():.0f} m")
    return hc


def crenulate_coast(hc, ocean_c, w, zones, dxc, P, seed):
    """The plains' coasts, crenulated (smooth fills and contours leave
    rounded lobes): along the shore of the plains (weight w) the land is
    nudged up and down by a band-limited noise (coves and low points every
    few hundred metres), where a hill spur comes within reach of the sea it
    runs out to a small rocky headland, and where a valley's drainage
    (>= cren_mouth_a) reaches the shore a short funnel-shaped notch opens.
    The other islands and the plateau are left. Returns heights and sea."""
    rng = _rng(seed, 0xC2E)
    ny, nx = hc.shape
    land = ~ocean_c
    mainl = land & zones["main_land"]
    d_sea = ndimage.distance_transform_edt(land) * dxc
    d_land = ndimage.distance_transform_edt(ocean_c) * dxc
    nz = spectral_noise(ny, rng, beta=2.2, lmax=900 / dxc, lmin=150 / dxc, pad=1.3)
    nz /= float(nz.std()) + 1e-9
    plainy = ndimage.gaussian_filter(np.where(mainl, w, 0.0), 2.0)
    near_l = mainl & (d_sea < P["cren_w"]) & (hc < 8.0) & (plainy > 0.4)
    near_o = ocean_c & (d_land < 0.6 * P["cren_w"]) & (hc > -4.0)
    near_o &= ndimage.binary_dilation(near_l, iterations=int(0.6 * P["cren_w"] / dxc) + 1)
    fade = np.where(land, 1.0 - d_sea / P["cren_w"], 1.0 - d_land / (0.6 * P["cren_w"]))
    # (biased a little upwards: the plain's land is low near the shore and
    # would otherwise lose more to the sea than it gains)
    out = np.where(near_l | near_o, hc + P["cren_h"] * (nz + 0.3) * np.clip(fade, 0.0, 1.0), hc)
    # spurs running out to the sea: hill ground within cren_spur of the
    # shore, across the plain, extended to a low headland
    hill = mainl & (hc > 25.0)
    d_hill, (iy, ix) = ndimage.distance_transform_edt(~hill, return_indices=True)
    d_hill = d_hill * dxc
    spur = (near_l | near_o) & (d_hill < P["cren_spur"]) & (nz > 0.3)
    rise = np.clip(hc[iy, ix] * 0.25 * (1.0 - d_hill / P["cren_spur"]), 0.0, 15.0)
    out = np.where(spur, np.maximum(out, np.minimum(rise, 2.0 + 0.04 * (P["cren_spur"] - d_hill))), out)
    # river-mouth notches where valleys reach the plain's shore
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), ny, nx, 1e-4)
    rcv, _, A = flow_routing(hf, ocean_c.ravel(), order, ny, nx, dxc)
    A = A.reshape(hc.shape)
    mouth = near_l & (d_sea <= dxc * 1.5) & (A >= P["cren_mouth_a"])
    if mouth.any():
        lab, nl = ndimage.label(mouth, structure=np.ones((3, 3)))
        pts = ndimage.maximum_position(A, lab, np.arange(1, nl + 1))
        notch = np.zeros(hc.shape, bool)
        for py, px_ in pts:
            # follow the drainage up from the mouth for a short reach
            c = py * nx + px_
            path = [c]
            # upstream: the neighbour draining into it with the largest area
            for _ in range(int(P["cren_notch_l"] / dxc)):
                y, x = divmod(path[-1], nx)
                best, ba = -1, 0.0
                for dy in (-1, 0, 1):
                    for dx_ in (-1, 0, 1):
                        yy, xx = y + dy, x + dx_
                        if 0 <= yy < ny and 0 <= xx < nx and rcv[yy * nx + xx] == path[-1] and A[yy, xx] > ba:
                            best, ba = yy * nx + xx, A[yy, xx]
                if best < 0:
                    break
                path.append(best)
            for k, c in enumerate(path):
                y, x = divmod(c, nx)
                r = max(1, int(round((P["cren_notch_w"] / dxc) * (1.0 - k / max(len(path), 1)))))
                notch[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = True
        notch &= near_l & (out < 10.0)
        out = np.where(notch, np.minimum(out, -0.8), out)
    # one sea: land in the band dipping below 0 joins it only where it opens
    # onto it; enclosed dips are land again
    wet = out < 0.0
    lab, nl = ndimage.label(wet, structure=np.ones((3, 3)))
    sea_ids = np.unique(lab[ocean_c & wet])
    oc = np.isin(lab, sea_ids[sea_ids > 0]) & wet
    out = np.where(~oc & (out < 0.3), np.maximum(out, 0.3), out)
    out = np.where(oc & ~ocean_c, np.minimum(out, -0.6), out)
    return out, oc


def ensure_ridge(hc, ocean_c, zones, P, dxc):
    """Keep the dividing ridge a barrier of moderate height: along its span
    (between the open ends' drops) every 100 m cross-section of the crest
    zone reaches ridge_crest_min and no cross-section stands much above
    the seed's crest_max. Where the
    evolved crest falls short (valley heads from both sides can meet in a
    deep saddle) or stands too high, the relief round the ridge line is
    scaled there: heights times a factor that varies smoothly along the
    ridge (interpolated, not per bin) and fades across it, so valleys and
    plains change little and nothing straight is stamped on the land.
    Returns the heights and the largest and smallest factors."""
    main = zones["main"]
    rd = zones["ridge"]
    a = _axial(hc.shape, main, dxc)
    d_sp = zones["d_sp"]
    land = ~ocean_c & zones["main_land"]
    band = land & (np.abs(d_sp) < 1200.0)
    if not band.any():
        return hc, 1.0, 1.0
    lo, hi = -(rd["lo_m"] + 0.03 * rd["L_lo"]), rd["hi_m"] + 0.03 * rd["L_hi"]
    # (the raise tapers off towards the coast: coastal slopes scaled up
    # only get planed by the slope cap into facets)
    taper = smoothstep(40.0, 350.0, ndimage.distance_transform_edt(~ocean_c) * dxc)
    w = np.exp(-(d_sp / P["ridge_bump_w"]) ** 2) * taper
    w_dn = np.exp(-(d_sp / (1.6 * P["ridge_bump_w"])) ** 2)
    k_hi, k_lo = 1.0, 1.0
    for it in range(3):
        a_bins, c, _ = _crest(hc, a, band, 100.0)
        fin = np.isfinite(c)
        tgt = np.full(c.shape, P["ridge_crest_min"])
        inside = (a_bins + 50.0 > lo) & (a_bins + 50.0 < hi) & fin
        if it == 0:
            k_up = np.where(inside, np.clip(1.08 * tgt / np.maximum(c, 50.0), 1.0, 2.2), 1.0)
        else:
            k_up = np.ones(c.shape)
        k_dn = np.where(fin, np.clip(rd["crest_max"] / np.maximum(c, 1.0), 0.55, 1.0), 1.0)
        if k_up.max() <= 1.0 and k_dn.min() >= 0.995:
            break
        k_up = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(k_up, 5), 3.0)  # reach ~200 m either side,
        k_dn = ndimage.gaussian_filter1d(ndimage.minimum_filter1d(k_dn, 5), 3.0)  # tapering along the ridge
        k_hi, k_lo = max(k_hi, float(k_up.max())), min(k_lo, float(k_dn.min()))
        f = ((1.0 + (np.interp(a, a_bins + 50.0, k_up) - 1.0) * w)
             * (1.0 + (np.interp(a, a_bins + 50.0, k_dn) - 1.0) * w_dn))
        hc = np.where(land, hc * f, hc)
    return hc, k_hi, k_lo


@njit(cache=True)
def _reach(H, src, g, dx):
    """Cells reachable from `src` by 8-neighbour steps that climb or fall
    at most g (m/m) each, on dry land (H >= 0): a road that may wind."""
    ny, nx = H.shape
    seen = src.copy()
    q = np.empty(ny * nx, np.int64)
    n = 0
    for i in range(ny):
        for j in range(nx):
            if src[i, j]:
                q[n] = i * nx + j
                n += 1
    k = 0
    while k < n:
        c = q[k]
        k += 1
        y = c // nx
        x = c - y * nx
        for dy in (-1, 0, 1):
            for dxx in (-1, 0, 1):
                if dy == 0 and dxx == 0:
                    continue
                yy = y + dy
                xx = x + dxx
                if yy < 0 or yy >= ny or xx < 0 or xx >= nx or seen[yy, xx]:
                    continue
                L = dx * (1.4142 if dy != 0 and dxx != 0 else 1.0)
                if abs(H[yy, xx] - H[y, x]) <= g * L and H[yy, xx] >= 0.0:
                    seen[yy, xx] = True
                    q[n] = yy * nx + xx
                    n += 1
    return seen


def crest_crossing(h, ocean, zones, dxc):
    """The gentlest road over the dividing ridge, on the final heights (8 m
    grid, lightly smoothed, as round_report): the least grade (8-neighbour
    steps, winding allowed) at which a road joins the lowland (under 30 m)
    of one side to that of the other while staying within the ridge's span
    (600 m in from its ends: over the crest, not round it). Returns
    {crossing_pct, crossing_xy_m (the highest point of that road)}."""
    n = h.shape[0]
    m = (n - 1) // 2
    half = (n - 1) * PX_FINE / 2
    H = h[:2 * m, :2 * m].reshape(m, 2, m, 2).mean(axis=(1, 3))
    land = H >= 0
    H = np.where(land, np.maximum(ndimage.gaussian_filter(H, 1.0), 0.0), -1.0)
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    out = {"crossing_pct": None, "crossing_xy_m": None}
    if nl == 0:
        return out
    main = lab == int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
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
    # where it crosses: the lowest point of the crest line on the road's
    # network (cells reached from both sides)
    both = _reach(Hs, A, hi_g, 2 * PX_FINE) & _reach(Hs, B, hi_g, 2 * PX_FINE) & (np.abs(d_sp) < 400.0)
    if both.any():
        k = int(np.argmax(np.where(both, H, -1.0)))
        ky, kx = divmod(k, m)
        out["crossing_xy_m"] = [round(kx * 2 * PX_FINE - half), round(half - ky * 2 * PX_FINE)]
        out["crossing_saddle_m"] = round(float(H[ky, kx]))
    return out


def ridge_report(h, ocean, zones, P):
    """How the main island's ridge divides it, on a 16 m grid: crest length
    (cross-sections whose highest point is >= 350 m) over the island's
    length, the lowest saddle (the lowest cross-section top along the high
    crest, 600 m in from its ends), land < 3 % slope on each side, and the
    other islands (area, flat share, top). (The way round: round_report.)"""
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
    # the island's own length (islets tied on by tombolos not counted)
    own = mid & zones["main_land"][:h16.shape[0], :h16.shape[1]]
    length = float(a[own].max() - a[own].min())
    band = mid & (np.abs(d_sp) < 1500.0)
    a_bins, c, _ = _crest(h16, a, band, 100.0)
    high = np.isfinite(c) & (c >= 350.0)
    out = {"island_length_km": round(length / 1000, 1),
           "crest_length_km": round(high.sum() * 0.1, 1),
           "crest_share": round(high.sum() * 100.0 / max(length, 1.0), 2),
           "crest_peak_m": round(float(c[np.isfinite(c)].max())),
           "ends_open": [bool(e) for e in zones["ridge"]["ends"]]}
    A = mid & (d_sp > 400.0) & (h16 < 80.0)
    B = mid & (d_sp < -400.0) & (h16 < 80.0)
    if high.any() and A.any() and B.any():
        # the crest: the lowest cross-section top within the high crest's
        # extent, away from its ends (where the way round goes)
        a_lo, a_hi = a_bins[high].min() + 600.0, a_bins[high].max() + 100.0 - 600.0
        inner = np.isfinite(c) & (a_bins >= a_lo) & (a_bins + 100.0 <= a_hi)
        out["lowest_saddle_m"] = round(float(c[inner].min())) if inner.any() else None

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
          f"way round level {rd['level']} ({RIDGE_LEVELS[rd['level']]}), no designed passes")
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
    hc = _raise_relief_zoned(hc, order, rcv, A, zones, ocean_c | held, P)
    # the islets' domes: less raised (their flanks otherwise reach the slope
    # cap and are planed into facets)
    sat = zones["sat_land"] & ~zones["main_land"] & ~ocean_c
    hc = np.where(sat, hc * P["sat_relief"], hc)
    hc, lift, lower = ensure_ridge(hc, ocean_c, zones, P, dxc)
    log(f"ridge relief scaled x{lift:.2f} where the crest was low, x{lower:.2f} where high "
        f"(cap {rd['crest_max']:.0f} m)")
    hc, ocean_c, plat_info = plateau_table(hc, ocean_c, zones, dxc, P, seed)
    hc0 = hc
    hc, w_bp = alluvial_fill(hc0, ocean_c, zones, dxc, P, seed)
    n_boost = 0
    if rd["round"]:
        # (the way round only where the level has one)
        hc, w_bp, n_boost, ocean_c = ensure_route_round(hc0, ocean_c, zones, dxc, P, seed, w_bp)
    if plat_info:
        # the tableland is finished: no plain fill or footslope on it (they
        # would bend its way up into steps)
        pmk = plat_info["land"] & ~ocean_c
        hc = np.where(pmk, hc0, hc)
        w_bp = np.where(pmk, 0.0, w_bp)
    hc, ocean_c = crenulate_coast(hc, ocean_c, w_bp, zones, dxc, P, seed)
    log(f"alluvial plains: {(w_bp > 0.9).sum() * dxc ** 2 / 1e6:.1f} km^2"
        + (f" ({n_boost} strand plain(s) built out to join the lowland round the ridge)" if n_boost else ""))
    if args.debug:
        Image.fromarray(colorize(hc, dxc)).save(f"{args.out}_dbg1_evolved.png")
    hc, flat_c = valley_floors(hc, ocean_c, held | (w_bp > 0.9), zones["mtn"], P, dxc,
                               dbg=args.out if args.debug else None)
    flat_c = np.maximum(flat_c, w_bp)
    if plat_info:
        flat_c = np.maximum(flat_c, 0.8 * plat_info["spur"])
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
    # the hills and the ridge are sampled through a smooth ~isl_warp
    # displacement (own random stream): straight threshold-slope crests and
    # spurs bend; plains stay put
    disp = None
    if P["isl_warp"] > 0:
        wrng = _rng(seed, 0xA4)
        flat_d = ndimage.maximum_filter(np.clip(flat_c, 0.0, 1.0), size=int(2 * 150.0 / dxc) + 1)
        # (none near the map edges: a displaced coast must not move into the
        # edge band, isl_edge_keep)
        yc_, xc_ = np.mgrid[0:nc, 0:nc] * dxc
        e_c = np.minimum(np.minimum(xc_, (nc - 1) * dxc - xc_), np.minimum(yc_, (nc - 1) * dxc - yc_))
        del yc_, xc_
        wgt = (smoothstep(0.15, 0.5, zones["hill"] + zones["spine"]) * (1.0 - flat_d) * P["isl_warp"] / dxc
               * smoothstep(P["isl_edge_keep"] + 100.0, P["isl_edge_keep"] + 700.0, e_c))
        wgt = ndimage.gaussian_filter(wgt, 4.0)
        disp = np.stack([spectral_noise(nc, wrng, beta=3.0, lmax=1600 / dxc, lmin=400 / dxc) * wgt
                         for _ in range(2)])
        if P["isl_warp_fine"] > 0:
            # and a finer one (own stream): the evolution's straight
            # threshold-slope crests and grid-row valleys (~0.5 km) bend too
            frng = _rng(seed, 0xA5)
            wf = wgt * (P["isl_warp_fine"] / P["isl_warp"])
            disp = disp + np.stack([spectral_noise(nc, frng, beta=2.6, lmax=600 / dxc, lmin=160 / dxc) * wf
                                    for _ in range(2)])
    h, fpw, Kf, plat_f, mtn_f, slope_s = upsample(n, hc, flat_c, K, zones["plat"], zones["mtn"],
                                                  w_det, w_rid, P["k_fine"] / P["k"], disp)
    del disp
    tab_f = resample(n, [(plat_info["table"], 1)])[0] if plat_info else None
    # the 4 m gullies cut less in the foothills away from the spine (rolling
    # hill country: fewer steep gully walls)
    near_s, = resample(n, [(np.where(zones["main_land"], smoothstep(0.03, 0.35, zones["spine"]), 1.0), 1)])
    Kf = Kf * (P["foot_k_fine"] + (1.0 - P["foot_k_fine"]) * near_s)
    del near_s
    del w_det, w_rid
    vfoot = np.zeros((n, n), bool)
    vinfo = None
    if v:
        kland = float(np.median(Kf[h > 0]))
        h, vfoot, vinfo = build_volcano(h, v, PX_FINE, P)
        # the low apron by the coast counts as flat: no gullies cut into the
        # shore at 4 m (they made a sawtooth coast)
        fpw[vfoot] = smoothstep(25.0, 8.0, h[vfoot])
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

    # 6. fine incision (gullies follow the barrancos; it fills hollows
    # flat, which on hillsides get a sloping floor), then the craters
    h_pre = h.copy()
    h = fine_incision(h, ocean, fpw, Kf, slope_s, plat_f, P, args)
    h = _tilt_hollows(h, h_pre, ocean, P)
    del h_pre
    del Kf, slope_s, fpw
    if v:
        h, crater_keep = volcano_craters(h, v, vinfo, PX_FINE, P)
    pit_keep = crater_keep if v else np.zeros(h.shape, bool)
    if tab_f is not None:
        h, dkeep = dolines(h, ocean, tab_f, PX_FINE, _rng(seed, 0xD01), P)
        pit_keep = pit_keep | dkeep

    # 7. tombolos, then the sea floor and the harbours
    avoid = ndimage.binary_dilation(vfoot, iterations=100) if v else None
    h, ocean, n_tomb, necks = tombolos(h, ocean, avoid, PX_FINE, P, seed)
    h, ocean = keep_channels(h, ocean, PX_FINE, P)
    # a site (village, industry) on every other island
    excl = ndimage.binary_dilation(vfoot, iterations=25) if v else np.zeros(h.shape, bool)
    if tab_f is not None:
        excl |= tab_f > 0.5                            # the plateau's top is its site
    h, pads = islet_pads(h, ocean, excl, PX_FINE, P, seed)
    ocean = ocean & (h < 0)                         # (aprons grown for narrow islands' sites)
    if plat_info:
        sy4, sx4 = plat_info["site"][0] * UPSAMPLE, plat_info["site"][1] * UPSAMPLE
        lab_p, _ = ndimage.label(~ocean[::4, ::4], structure=np.ones((3, 3)))
        kp = lab_p[sy4 // 4, sx4 // 4]
        km2 = float((lab_p == kp).sum()) * (PX_FINE * 4) ** 2 / 1e6 if kp else 0.0
        pads.append(dict(y=sy4, x=sx4, r=150.0, z=float(h[sy4, sx4]), km2=km2, built=False))
    log(f"island sites: {sum(p['built'] for p in pads)} terraces built, "
        f"{sum(not p['built'] for p in pads)} islands flat enough already")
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
    room_h = 0.0
    if P["isl_karst"]:
        zk, karst_xy = karst_bay(ocean, vfoot, sites, shel, PX_FINE, P)
        if zk is not None and zk.max() > 0.5:
            isl_f = zk
            if P["isl_hong"]:
                dz = ndimage.distance_transform_edt(ocean[::4, ::4]) * PX_FINE * 4
                # (room for the island, its terrace (a site) and a channel: in
                # the karst bay, or else at its edge)
                need = 2.0 * P["isl_hong_r_min"] + P["isl_hong_site"] + P["isl_hong_channel"]
                # (and the map edges: its room ends isl_edge_keep short of them)
                pc4 = PX_FINE * 4
                yy4, xx4 = np.mgrid[0:dz.shape[0], 0:dz.shape[1]] * pc4
                side4 = (n - 1) * PX_FINE
                dz = np.minimum(dz, np.minimum(np.minimum(xx4, side4 - xx4), np.minimum(yy4, side4 - yy4))
                                - P["isl_edge_keep"])
                del yy4, xx4
                sc = np.where(zk[::4, ::4] > 0.6, dz, 0.0)
                if float(sc.max()) - 150.0 < need:
                    wide = ndimage.binary_dilation(zk[::4, ::4] > 0.3, iterations=int(1500.0 / (PX_FINE * 4)))
                    sc = np.where(wide, dz, 0.0)
                room = room_h = float(sc.max()) - 150.0
                if _rng(seed, 0x4087).random() >= P["isl_hong_p"]:
                    room = room_h = -1.0                # (on some maps only)
                if room > need:
                    j = int(np.argmax(sc))
                    ky, kx = divmod(j, sc.shape[1])
                    h, hong = hong_island(h, ocean, kx * 4 * PX_FINE, ky * 4 * PX_FINE, _rng(seed, 0x4086), P,
                                          room)
                    isl_f = np.where(ndimage.binary_dilation(hong, iterations=25), 0.0, isl_f).astype(np.float32)
                    ocean = _main_water(h < 0)
                    # its site: the middle of the sand terrace
                    ter = hong[::4, ::4] & (h[::4, ::4] > 0.5) & (h[::4, ::4] < 8.0)
                    if ter.any():
                        dt_ = ndimage.distance_transform_edt(ter)
                        ty, tx = np.unravel_index(int(np.argmax(dt_)), dt_.shape)
                        pads.append(dict(y=ty * 4, x=tx * 4, r=float(dt_.max()) * 16.0, z=float(h[ty * 4, tx * 4]),
                                         km2=float(hong.sum()) * PX_FINE ** 2 / 1e6, built=False))
            h = karst_islands(h, isl_f, ocean, PX_FINE, _rng(seed, 0x4A57), P)
            ocean &= h < 0
            log(f"sea karst round ({karst_xy[0] / 1000:.1f}, {karst_xy[1] / 1000:.1f}) km"
                + (", with a lagoon island" if hong.any() else f", no room for a lagoon island ({room_h:.0f} m)"))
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
    steep_k = ndimage.binary_dilation((isl_f > 0.2) | hong, iterations=8)
    h = soften_steep(h, ocean, steep_k | ndimage.binary_dilation(vfoot, iterations=10) | (plat_f > 0.3), P)
    h_cap = h.copy()
    h = slope_cap(h, ocean, steep_k, P)
    # where the cap planed a narrow ridge into two flat faces meeting in a
    # straight (grid-aligned) knife crest, the crest is rounded off: the
    # capped cells and their surroundings only lowered towards a light blur
    capped = ndimage.binary_dilation((h_cap - h) > 1.0, iterations=3) & ~ocean & ~steep_k
    del h_cap
    if capped.any():
        h = np.where(capped, np.minimum(h, ndimage.gaussian_filter(h, 1.5)), h)
    # one sea: water outside the main body (e.g. pockets the slope cap cut
    # below 0 at cliff feet) becomes land
    ocean = _main_water(h < 0)
    h = np.where((h < 0) & ~ocean, 0.3, h)
    _, nw = ndimage.label(h < 0, structure=np.ones((3, 3)))

    # sand specks (islets lower than 1 m) go under
    h, ocean = _sink_specks(h, ocean)
    # closed hollows on land (behind fills, between knolls) drain: filled
    # with a faint slope towards their outlet; the craters stay
    h = fill_land_pits(h, ocean, pit_keep, P)
    # water joined to the sea only through a diagonal (corner) link: the
    # game may not see it as sea; it becomes land (a damp hollow); so does any pocket left below 0
    lab4, n4 = ndimage.label(h < 0)
    if n4 > 1:
        main4 = lab4 == int(np.argmax(np.bincount(lab4.ravel())[1:])) + 1
        h = np.where((h < 0) & ~main4, 0.3, h)
        ocean = main4
    # water at least 0.1 m deep, land at least 0.1 m high: the 16-bit
    # heightmap cannot turn a near-zero cell to the other side
    h = np.where(h < 0, np.minimum(h, -0.1), np.maximum(h, 0.1))
    # sea on every edge: no land within isl_edge_keep of them (every stage
    # keeps clear; this is the check)
    ke = int(P["isl_edge_keep"] / PX_FINE)
    eb = np.zeros(h.shape, bool)
    eb[:ke, :] = eb[-ke:, :] = eb[:, :ke] = eb[:, -ke:] = True
    edge_land = float((eb & (h >= 0)).sum()) * PX_FINE ** 2 / 1e6
    if edge_land > 0:
        log(f"WARNING: {edge_land:.3f} km^2 of land within {P['isl_edge_keep']:.0f} m of the map edges")
    del eb

    # 10. report and export
    rep = ridge_report(h, ocean, zones, P)
    rep.update(round_report(h, ocean, zones, dxc))
    rep.update(crest_crossing(h, ocean, zones, dxc))
    rep["way_round_level"] = int(rd["level"])
    log(f"way round level {rd['level']} ({RIDGE_LEVELS[rd['level']]}): "
        f"over the crest at {rep.get('crossing_pct')} % (lowest saddle {rep.get('lowest_saddle_m')} m); "
        f"round it (crest zone blocked) {rep.get('round_grade_pct')} %, lowland parts at 8 %: {rep.get('round_parts_8pct')}")
    pad_stats = pad_report(h, ocean, pads, PX_FINE)
    plat_stats = plateau_report(h, ocean, plat_info, PX_FINE)
    if plat_stats:
        log(f"plateau island: {plat_stats}")
    log("island sites: " + "; ".join(f"{q['island_km2']} km^2: {q['slope150_pct']} % within 150 m, "
                                     f"{q['water_m']} m from the water" for q in pad_stats))
    # the interior/mountain biome follows the terrain (height, feathered),
    # not the layout's zones
    mrng = _rng(seed, 0x317)
    mn, = resample(n, [(_coarse_noise(nc, mrng, 2500.0, 300.0), 1)])
    mtn_f = smoothstep(P["mtn_biome_h"] - 60.0, P["mtn_biome_h"] + 60.0,
                       ndimage.gaussian_filter(h, 6.0) + 50.0 * mn).astype(np.float32)
    log(f"ridge: crest {rep.get('crest_length_km')} of {rep.get('island_length_km')} km, lowest saddle "
        f"{rep.get('lowest_saddle_m')} m; flat "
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
                      "way_round_terraces_xy_m": [[round(x - half), round(half - y)]
                                                  for x, y in zones.get("terraces", [])],
                      "island_sites": pad_stats,
                      "plateau_island": plat_stats,
                      "infill_km2": round(infill_km2, 1),
                      "ridge": rep,
                      "volcano": vol_stats,
                      "plateau_island_xy_m": None if pl is None else [round(pl["cx"] - half), round(half - pl["cy"])],
                      "tombolos": n_tomb,
                      "tombolos_xy_m": [[round(x - half), round(half - y)] for x, y in necks],
                      "karst_islets_xy_m": None if karst_xy is None else
                      [round(karst_xy[0] - half), round(half - karst_xy[1])],
                      "lagoon_island": bool(hong.any()),
                      "coral_cays_xy_m": [[round(x - half), round(half - y)] for x, y in cays],
                      "water_bodies": int(nw),
                      "edge_land_km2": round(edge_land, 3),
                      "deep_harbours_xy_m": [[round(x * PX_FINE - half), round(half - y * PX_FINE)]
                                             for x, y in sites],
                      "islets_layer_km2": round(float(isl.sum()) * PX_FINE ** 2 / 1e6, 2),
                  })
