"""Coarse paleo island layout: main island, dividing ridge, satellites, plateau, uplift, and rock."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import ndimage

from ..grid_utils import largest_component
from ..noise import smoothstep, spectral_noise
from ._common import _edge_dist
from .plateau import _plateau_t, plateau_mask, plateau_spec
from .volcano import volcano_spec


def _se_area(n: float) -> float:
    """Area of the unit superellipse ``|x|^n + |y|^n = 1`` (``pi`` for ``n = 2``)."""
    return 4.0 * math.gamma(1.0 + 1.0 / n) ** 2 / math.gamma(1.0 + 2.0 / n)


def _ellipse_land(
    X: np.ndarray,
    Y: np.ndarray,
    c: np.ndarray,
    phi: float,
    La: float,
    Lb: float,
    bend: float,
    nz: np.ndarray,
    amp: float,
    n_se: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Main-island land potential (``< 1`` = land; noisy, bent superellipse of
    exponent *n_se*) and its frame ``(a along axis, b across)``."""
    ca, sa = math.cos(phi), math.sin(phi)
    a = (X - c[0]) * ca + (Y - c[1]) * sa
    b = -(X - c[0]) * sa + (Y - c[1]) * ca
    b = b - bend * Lb * ((a / La) ** 2 - 0.33)
    e = (np.abs(a / La) ** n_se + np.abs(b / Lb) ** n_se) ** (1.0 / n_se) + amp * nz
    return e, a, b


def _place_main_island(
    X: np.ndarray,
    Y: np.ndarray,
    nz: np.ndarray,
    C: np.ndarray,
    side: float,
    a_main: float,
    n_se: float,
    vol: bool,
    v: Mapping[str, Any] | None,
    joined: bool,
    r_out: float,
    a_volc: float,
    g: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    """Search for the largest fitting main-island (+ optional volcano) configuration."""
    amp = P["isl_outline"]
    margin = P["isl_edge_margin"]
    st = 8                                            # coarse search grid
    Xs, Ys, nzs = X[::st, ::st], Y[::st, ::st], nz[::st, ::st]
    d_edge_s = _edge_dist(Xs, Ys, side)

    def config(
        s: float,
        phi: float,
        asp: float,
        psi: float,
        strait: float,
        bend: float,
        jit: np.ndarray,
        grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> dict[str, Any]:
        Xg, Yg, nzg = grid
        La = s * math.sqrt(a_main * asp / _se_area(n_se))
        Lb = La / asp
        u = np.array([math.cos(phi + psi), math.sin(phi + psi)])
        if vol:
            assert v is not None
            re = La * Lb / (abs(Lb * math.cos(psi)) ** n_se + abs(La * math.sin(psi)) ** n_se) ** (1.0 / n_se)
            # The paleo coast recedes with the rise; the strait is set exactly in place_volcano.
            D = 0.9 * re + v["r_c"] + (strait if not joined else -P["volc_overlap"] * v["r_c"])
            w_v = a_volc / (a_volc + math.pi * La * Lb)
        else:
            D, w_v = 0.0, 0.0
        cm = C + jit - u * D * w_v
        cv = cm + u * D
        pot, a, b = _ellipse_land(Xg, Yg, cm, phi, La, Lb, bend, nzg, amp, n_se)
        dv = np.hypot(Xg - cv[0], Yg - cv[1]) if vol else np.full(Xg.shape, 1e9)
        if vol and not joined:
            assert v is not None
            pot = pot + 2.0 * smoothstep(v["r_c"] + strait + 500.0, v["r_c"] + 0.6 * strait, dv)
        return dict(La=La, Lb=Lb, cm=cm, cv=cv, u=u, e=pot, a=a, b=b, dv=dv)

    def fits(cfg: Mapping[str, Any]) -> bool:
        cv = cfg["cv"]
        return (
            not ((cfg["e"] < 1.0) & (d_edge_s < margin)).any()
            and (not vol or min(cv[0], side - cv[0], cv[1], side - cv[1]) > r_out + 0.85 * margin)
        )

    best: tuple[float, dict[str, Any]] | None = None
    for _ in range(80):
        phi = g.uniform(0, math.pi)
        asp = g.uniform(P["isl_aspect_min"], P["isl_aspect_max"])
        psi, strait = 0.0, 0.0
        if joined:
            psi = g.choice([0.0, math.pi]) + g.normal(0, 0.45)
        elif vol:
            psi = (
                g.choice([0.5 * math.pi, -0.5 * math.pi, 0.0, math.pi], p=[0.35, 0.35, 0.15, 0.15])
                + g.normal(0, 0.35)
            )
            strait = g.uniform(P["volc_strait_min"], P["volc_strait_max"])
        # Separate volcano beside the island sits on its concave side (Lonthor round Banda Api).
        bend = P["isl_bend"] * g.uniform(-1, 1)
        if vol and not joined and abs(math.sin(psi)) >= 0.5:
            bend = P["isl_bend"] * g.uniform(0.3, 1.0) * float(np.sign(math.sin(psi)))
        jit = g.normal(0, 500.0, 2)
        lo, hi = 0.5, 1.15                     # bisection on the island's scale
        for _ in range(9):
            s = 0.5 * (lo + hi)
            ok = fits(config(s, phi, asp, psi, strait, bend, jit, (Xs, Ys, nzs)))
            lo, hi = (s, hi) if ok else (lo, s)
        cfg = config(lo, phi, asp, psi, strait, bend, jit, (Xs, Ys, nzs))
        if (cfg["e"] < 1.0).any() and fits(cfg):
            score = (cfg["e"] < 1.0).sum() * (0.92 + 0.16 * g.random())
            if best is None or score > best[0]:
                best = (score, dict(s=lo, phi=phi, asp=asp, psi=psi, strait=strait, bend=bend, jit=jit))
    if best is None:
        raise RuntimeError("island layout: no configuration fits the map")
    m = best[1]
    c = config(m["s"], m["phi"], m["asp"], m["psi"], m["strait"], m["bend"], m["jit"], (X, Y, nz))
    main_land = ndimage.binary_fill_holes(largest_component(c["e"] < 1.0, conn8=True))
    return m, c, main_land


def _place_satellites(
    nc: int,
    dxc: float,
    X: np.ndarray,
    Y: np.ndarray,
    nz: np.ndarray,
    cm: np.ndarray,
    main_land: np.ndarray,
    d_edge: np.ndarray,
    dv: np.ndarray,
    vol: bool,
    r_out: float,
    want_plateau: bool,
    gs: np.random.Generator,
    gp: np.random.Generator,
    gv: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[float, float, float]],
    dict[str, Any] | None,
    np.ndarray,
    np.ndarray,
]:
    """Place the second granite island, optional limestone plateau island, and granite islets."""
    margin = P["isl_edge_margin"]
    d_main = ndimage.distance_transform_edt(~main_land) * dxc
    # Small-scale shape for the islets: headlands, coves, several summits.
    nz_s = spectral_noise(nc, gs, beta=2.6, lmax=700 / dxc, lmin=150 / dxc, pad=1.3)
    nz_u = spectral_noise(nc, gs, beta=2.6, lmax=900 / dxc, lmin=200 / dxc, pad=1.3)
    sats: list[tuple[float, float, float]] = []
    sat_pot = np.full((nc, nc), np.inf)
    sat_u = np.zeros((nc, nc))
    sat_plain = np.zeros((nc, nc))
    plateau: dict[str, Any] | None = None

    def add_islet(sx: float, sy: float, R: float, el: float, u: float, apron: float = 0.0) -> None:
        """Granite dome or multi-summit ridge island standing off-centre on a leeward apron."""
        nonlocal sat_pot, sat_u, sat_plain
        ang = gs.uniform(0, math.pi)
        ridge = R >= 450.0 and gv.random() < P["sat_ridge_p"]
        if ridge:
            el = gv.uniform(1.8, 2.4)
        da = (X - sx) * math.cos(ang) + (Y - sy) * math.sin(ang)
        db = -(X - sx) * math.sin(ang) + (Y - sy) * math.cos(ang)
        pot = np.hypot(da / (R * el), db * el / R) + 0.25 * nz + 0.18 * nz_s
        uu = np.where(
            pot < 1.0,
            u * np.exp(-np.clip(pot, 0, 1) ** 2 * 1.5) * np.clip(0.75 + 0.35 * nz_u, 0.3, 1.4),
            0.0,
        )
        if ridge:
            uu *= 0.75 + 0.35 * np.cos(math.pi * gv.uniform(1.2, 2.2) * da / (R * el) + gv.uniform(0, 2 * math.pi))
        if apron > 0:
            pa = math.atan2(cm[1] - sy, cm[0] - sx) + gs.uniform(-0.9, 0.9)
            scale = R
            if ridge:
                # Along the lee side of the ridge, facing the main island.
                dm = math.atan2(cm[1] - sy, cm[0] - sx)
                pa = min(
                    (ang + math.pi / 2, ang - math.pi / 2),
                    key=lambda q: abs((q - dm + math.pi) % (2 * math.pi) - math.pi),
                )
                scale = R / el
            pr = ((X - sx) * math.cos(pa) + (Y - sy) * math.sin(pa)) / scale + 0.3 * nz
            f0 = 1.0 - 2.0 * apron                    # share of a disc beyond x = f0 R ~ apron
            low = smoothstep(f0 - 0.3, f0 + 0.2, pr)
            uu *= 1.0 - 0.92 * low
            sat_plain = np.maximum(sat_plain, np.where(pot < 1.0, low, 0.0))
        sat_pot = np.minimum(sat_pot, pot)
        sat_u = np.maximum(sat_u, uu)
        sats.append((sx, sy, R))

    def free_space(gap: float) -> np.ndarray:
        f = np.minimum(d_main - gap, d_edge - margin)
        if vol:
            f = np.minimum(f, dv - r_out - gap)
        for sx, sy, sr in sats:
            f = np.minimum(f, np.hypot(X - sx, Y - sy) - sr * 1.3 - gap)
        if plateau is not None:
            f = np.minimum(f, np.hypot(X - plateau["cx"], Y - plateau["cy"]) - plateau["R"] * 1.4 - gap)
        return f

    # Second granite island (Koh Tao, Lamma) in the largest free space, with a coastal plain.
    free = free_space(P["isl2_gap"])
    if free.max() > P["isl2_r_min"] / 0.8:
        cand = np.flatnonzero((free > 0.92 * free.max()).ravel())
        j = cand[gs.integers(cand.size)]
        jy, jx = divmod(j, nc)
        R2 = min(0.8 * free[jy, jx], P["isl2_r_max"])
        add_islet(jx * dxc, jy * dxc, R2, gs.uniform(1.0, 1.5), P["isl2_u"], gs.uniform(0.35, 0.5))

    # Limestone plateau island (Nusa Penida) in the next largest space.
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

    # Granite islets.
    n_sat = int(gs.integers(P["sat_n_min"], P["sat_n_max"] + 1))
    for i in range(n_sat):
        R = gs.uniform(P["sat_r_min"], P["sat_r_max"])
        # The first one close in: a tombolo candidate.
        gmin, gmax = (
            (P["sat_gap_min"], P["sat_gap_min"] + 450.0)
            if i == 0
            else (P["sat_gap_min"] + 250, P["sat_gap_max"])
        )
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
        # Islets big enough for a village or an industry stand on an apron.
        add_islet(
            jx * 4 * dxc,
            jy * 4 * dxc,
            R,
            gs.uniform(1.0, 1.6),
            P["sat_u"],
            gs.uniform(0.3, 0.45) if R >= P["sat_apron_r"] else 0.0,
        )
    return sat_pot < 1.0, sat_u, sat_plain, sats, plateau, nz_s, nz_u


def _build_ridge_and_zones(
    nc: int,
    dxc: float,
    a: np.ndarray,
    b: np.ndarray,
    phi: float,
    Lb: float,
    psi: float,
    vol: bool,
    joined: bool,
    main_land: np.ndarray,
    sat_land: np.ndarray,
    sat_plain: np.ndarray,
    pm: np.ndarray,
    plateau: dict[str, Any] | None,
    dist_in: np.ndarray,
    g: np.random.Generator,
    gn: np.random.Generator,
    gr: np.random.Generator,
    gv: np.random.Generator,
    ridge_seed: int,
    P: Mapping[str, Any],
) -> dict[str, Any]:
    """Construct the dividing ridge frame, open/closed ends, coastal plains, and hill zones."""
    sig = float(g.choice([-1.0, 1.0]))
    if vol and not joined and abs(math.sin(psi)) > 0.4:
        # Steep side faces a separate volcano: a strait between steep shores (Banda Neira).
        sig = float(np.sign(math.sin(psi)))
    wob = spectral_noise(nc, gn, beta=3.0, lmax=6000 / dxc, lmin=2000 / dxc, pad=1.3, aniso=(phi + math.pi / 2, 3.0))
    L_lo = float(-np.quantile(a[main_land], 0.001))
    L_hi = float(np.quantile(a[main_land], 0.999))
    a_n = np.where(a < 0, a / L_lo, a / L_hi)
    off = P["isl_spine_off"] * (1.0 - 0.8 * smoothstep(0.35, 0.9, np.abs(a_n)))
    # Towards the ends the ridge line follows the land's own centreline.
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
    # Hill country round the ridge keeps its breadth; only the steep spine itself is narrower.
    w_h = np.where(steep, P["isl_hills_w_steep"], P["isl_hills_w_broad"]) * Lb
    across_h = np.exp(-(d_sp / w_h) ** 2)

    # Ends: open end drops to a lowland gap; closed end runs out to a headland.
    if joined:
        open_hi = math.cos(psi) > 0            # the end facing the volcano: the saddle
        ends = (not open_hi, open_hi)
        if gr.random() < P["ridge_both_open"]:
            ends = (True, True)
    else:
        ends = (
            (True, True)
            if gr.random() < P["ridge_both_open"]
            else ((True, False) if gr.random() < 0.5 else (False, True))
        )
    # The way round (own stream): 0 none (both ends headlands), 1 at one end.
    lr = np.random.default_rng([ridge_seed, 0x0BE7])
    level = int(lr.integers(0, 2)) if int(P["isl_ridge_open"]) < 0 else min(int(P["isl_ridge_open"]), 1)
    has_round = level == 1
    if not has_round:
        ends = (False, False)
    elif not (ends[0] or ends[1]):
        ends = (True, False) if lr.random() < 0.5 else (False, True)
    e_open = [gr.uniform(P["ridge_end_min"], P["ridge_end_max"]) for _ in range(2)]
    # An open end stops at least ridge_gap_min before the ridge line leaves the land.
    line = ndimage.binary_closing(main_land & (np.abs(d_sp) < 800.0), iterations=int(300.0 / dxc))
    lab_l, nl_l = ndimage.label(line, structure=np.ones((3, 3)))
    if nl_l:
        ci = lab_l[np.unravel_index(np.argmin(np.where(line, np.abs(a) + np.abs(d_sp), np.inf)), a.shape)]
        on = (lab_l == ci) & (np.abs(d_sp) < 2.0 * dxc)
        if on.any():
            ridge_tips = (float(-a_n[on].min()), float(a_n[on].max()))
            e_open = [max(0.35, min(eo, tip_pos - P["ridge_gap_min"])) for eo, tip_pos in zip(e_open, ridge_tips)]
    lo_end = e_open[0] if ends[0] else P["ridge_closed_end"]
    hi_end = e_open[1] if ends[1] else P["ridge_closed_end"]
    along = smoothstep(lo_end + 0.12, lo_end, -a_n) * smoothstep(hi_end + 0.12, hi_end, a_n)

    # Beyond an open end: lowland gap across the island, optionally followed by a tip hill massif.
    gnz = (
        spectral_noise(nc, gr, beta=3.0, lmax=4000 / dxc, lmin=1000 / dxc, pad=1.3)
        + 0.5 * spectral_noise(nc, gr, beta=2.6, lmax=1200 / dxc, lmin=300 / dxc, pad=1.3)
    )
    endlow = np.zeros_like(a_n)
    tip_massifs = [gr.random() < P["ridge_tip_massif"] for _ in range(2)]
    for side_open, end_pos, x_ax, has_tip in (
        (ends[0], lo_end, -a_n, tip_massifs[0]),
        (ends[1], hi_end, a_n, tip_massifs[1]),
    ):
        if not side_open:
            continue
        xx_ax = x_ax + 0.1 * gnz
        band = smoothstep(end_pos + 0.06, end_pos + 0.12, xx_ax)
        if has_tip:
            band *= 1.0 - smoothstep(end_pos + 0.3, end_pos + 0.38, xx_ax)
        endlow = np.maximum(endlow, band)
    sad = spectral_noise(nc, gn, beta=2.6, lmax=5000 / dxc, lmin=1500 / dxc, pad=1.3, aniso=(phi + math.pi / 2, 2.5))
    saddle = 1.0 - P["isl_saddle_depth"] * smoothstep(-0.2, 1.2, sad)
    # Pocket plains along the steep side's coast and a wrap strip near an open end.
    steep_out = np.clip(sig * d_sp / ((1.0 - P["isl_spine_off"]) * Lb), 0.0, None)
    edge_n = spectral_noise(nc, gv, beta=2.8, lmax=2500 / dxc, lmin=350 / dxc, pad=1.3)
    edge_n /= edge_n.std() + 1e-9
    wrap = smoothstep(P["ridge_wrap_w"] + 250.0, P["ridge_wrap_w"], dist_in + 220.0 * edge_n) * main_land
    ew = np.zeros_like(a_n)
    if ends[0]:
        ew = np.maximum(ew, wrap * smoothstep(lo_end - P["ridge_wrap"], lo_end - P["ridge_wrap"] + 0.1, -a_n))
    if ends[1]:
        ew = np.maximum(ew, wrap * smoothstep(hi_end - P["ridge_wrap"], hi_end - P["ridge_wrap"] + 0.1, a_n))
    near_end = np.zeros_like(a_n)
    if ends[0]:
        near_end = np.maximum(near_end, smoothstep(lo_end, lo_end + 0.04, -a_n))
    if ends[1]:
        near_end = np.maximum(near_end, smoothstep(hi_end, hi_end + 0.04, a_n))
    ew *= 1.0 - smoothstep(0.3, 0.6, across) * (1.0 - near_end)
    endlow = np.maximum(endlow, ew)
    pn = spectral_noise(nc, gn, beta=3.0, lmax=3500 / dxc, lmin=900 / dxc, pad=1.3)
    pocket = (
        smoothstep(0.4, 0.75, steep_out)
        * smoothstep(P["isl_pocket_q"] - 0.3, P["isl_pocket_q"] + 0.3, pn)
        * steep
        * main_land
    )
    # Coastal plain on the outer part of the broad side, broken by spurs but joined by a bench.
    broad_d = np.clip(-sig * d_sp / ((1.0 + P["isl_spine_off"]) * Lb), 0, None)
    plain = smoothstep(1.0 - P["isl_plain_frac"] - 0.15, 1.0 - P["isl_plain_frac"] + 0.2, broad_d)
    plain *= ~steep
    pp = spectral_noise(nc, gn, beta=3.0, lmax=6000 / dxc, lmin=2000 / dxc, pad=1.3)
    qp = float(np.quantile(pp[main_land & (plain > 0.5)], P["isl_plain_gaps"])) if (plain > 0.5).any() else 0.0
    plain *= smoothstep(qp - 0.25, qp + 0.25, pp)
    bench = smoothstep(P["isl_bench_w"] + 200.0, P["isl_bench_w"], dist_in + 180.0 * edge_n) * (~steep) * main_land
    plain = np.maximum(np.maximum(np.maximum(plain, bench), ew) * main_land, sat_plain)
    if plateau is not None:
        plateau["low"] = pm * (1.0 - smoothstep(0.05, 0.2, plateau["t"] + 0.05 * pp))
        plain = np.maximum(plain, plateau["low"])
    # Granite hill massifs and lowland basins between them (Phuket, Koh Samui).
    hm = (
        spectral_noise(nc, gn, beta=3.0, lmax=5000 / dxc, lmin=1200 / dxc, pad=1.3)
        + 0.35 * spectral_noise(nc, gn, beta=2.5, lmax=2000 / dxc, lmin=600 / dxc, pad=1.3)
    )
    ml = main_land & (plain < 0.5)
    q = float(np.quantile(hm[ml], P["isl_frac_low"])) if ml.any() else -9.0
    core = smoothstep(0.3, 0.7, across_h * along)
    hill = (
        np.maximum(smoothstep(q - 0.3, q + 0.3, hm), core)
        * (1.0 - plain)
        * (1.0 - endlow)
        * (1.0 - 0.85 * pocket)
        * main_land
    )
    hill = np.maximum(hill, np.where(sat_land, 1.0 - 0.9 * sat_plain, 0.0))
    spine = across * along * saddle * (1.0 - 0.6 * pocket) * (1.0 - ew)
    low = np.clip(1.0 - hill, 0.0, 1.0) * (main_land | sat_land) * (1.0 - smoothstep(0.15, 0.4, spine))
    return dict(
        sig=sig,
        d_sp=d_sp,
        w=w,
        w_h=w_h,
        across_h=across_h,
        along=along,
        saddle=saddle,
        pocket=pocket,
        ew=ew,
        endlow=endlow,
        plain=plain,
        hill=hill,
        spine=spine,
        low=low,
        ends=ends,
        lo_end=lo_end,
        hi_end=hi_end,
        level=level,
        has_round=has_round,
        L_lo=L_lo,
        L_hi=L_hi,
    )


def _build_uplift_and_rock(
    nc: int,
    dxc: float,
    X: np.ndarray,
    Y: np.ndarray,
    phi: float,
    ocean: np.ndarray,
    main_land: np.ndarray,
    sat_land: np.ndarray,
    sat_u: np.ndarray,
    pm: np.ndarray,
    plateau: Mapping[str, Any] | None,
    dist_in: np.ndarray,
    rz: Mapping[str, Any],
    gu: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute uplift *U*, erodibility *K*, initial surface *h0*, and slope/diffusivity fields."""
    d_sp, w, w_h = rz["d_sp"], rz["w"], rz["w_h"]
    hill, spine = rz["hill"], rz["spine"]
    hn = spectral_noise(nc, gu, beta=2.6, lmax=5000 / dxc, lmin=1500 / dxc, pad=1.3)
    # Hill uplift falls off away from the ridge line into rolling foothills.
    foot = np.where(
        main_land,
        P["isl_hill_far"] + (1.0 - P["isl_hill_far"]) * np.exp(-(d_sp / (P["isl_hill_far_w"] * w_h)) ** 2),
        1.0,
    )
    U = (
        P["isl_u_low"]
        + (P["isl_u_hill"] - P["isl_u_low"]) * hill * foot * np.clip(1.0 + 0.35 * hn, 0.3, 2.0)
        + P["isl_u_spine"] * spine ** 1.5 * main_land
        + sat_u
        + P["isl_u_foothill"]
        * (rz["across_h"] * rz["along"] * rz["saddle"] * (1.0 - 0.6 * rz["pocket"]) * (1.0 - rz["ew"])) ** 1.5
        * main_land
    )
    if plateau is not None:
        tp = plateau["t"]
        U = np.where(pm, P["isl_plateau_u"] * (0.12 + 0.88 * tp) * (1.0 - 0.9 * plateau["low"]), U)
    U[ocean] = 0.0

    # Erodibility: jointed granite with blotches, softer in the lowlands.
    sw = spectral_noise(nc, gu, beta=2.5, lmax=4000 / dxc, pad=1.3)
    coord = ((X * math.cos(phi + 0.6) + Y * math.sin(phi + 0.6)) / 900.0) + 0.6 * sw
    blot = spectral_noise(nc, gu, beta=2.2, lmax=6000 / dxc, lmin=400 / dxc, pad=1.3)
    K = (
        P["k"]
        * np.exp(0.25 * np.sin(2 * math.pi * coord) + 0.3 * blot)
        * (1.0 + 0.6 * (1.0 - hill))
        * (1.0 - 0.25 * spine)
    )

    n0 = np.abs(spectral_noise(nc, gu, beta=2.2, lmax=2000 / dxc, lmin=50 / dxc))
    h0 = 1.0 + P["plain_grad"] * dist_in + 2.0 * n0 + 20.0 * hill + 60.0 * spine
    if plateau is not None:
        K = np.where(pm, K * P["isl_plateau_k"], K)              # reef limestone: resistant
        h0 = np.where(pm, 5.0 + 0.5 * (plateau["h_high"] - plateau["h_low"]) * plateau["t"], h0)
    h0[ocean] = 0.0

    mtn = np.clip(2.0 * spine - 0.8, 0.0, 1.0) * main_land       # the ridge's core
    kd = P["kd"] + (P["kd_mtn"] - P["kd"]) * mtn
    s_c = np.full(kd.shape, math.tan(math.radians(P["s_c_deg"])))
    # Rolling foothills: gentler threshold slopes away from the ridge.
    near_r = np.exp(-(d_sp / (P["isl_steep_w"] * w)) ** 2)
    s_c = np.where(
        main_land,
        np.tan(np.radians(P["isl_far_s_c_deg"] + (P["s_c_deg"] - P["isl_far_s_c_deg"]) * near_r)),
        s_c,
    )
    # Islets' domes gentler so they stay below the slope cap.
    s_c = np.where(sat_land & ~main_land, math.tan(math.radians(P["sat_s_c_deg"])), s_c)
    plat = np.zeros_like(hill)
    if plateau is not None:
        plat = pm * smoothstep(0.5, 0.8, plateau["t"])
        s_c = np.where(plat > 0.3, math.tan(math.radians(P["isl_plateau_cliff_deg"])), s_c)
    return U, K, h0, mtn, kd, s_c, plat


def make_island_layout(
    nc: int,
    rng: np.random.Generator,
    dxc: float,
    P: Mapping[str, Any],
    water: float = 0.57,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Paleo land/sea, uplift, erodibility, initial surface, and zones on the
    coarse grid. Returns ``(ocean, U, K, h0, zones)``."""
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

    # Outline noise: broad lobes and peninsulas plus smaller headlands.
    nz = (
        spectral_noise(nc, gn, beta=3.0, lmax=7000 / dxc, lmin=1500 / dxc, pad=1.3)
        + 0.4 * spectral_noise(nc, gn, beta=2.5, lmax=2000 / dxc, lmin=500 / dxc, pad=1.3)
    )
    nz /= nz.std()
    nz = np.clip(nz, -1.2, 2.2)

    other = P["isl_other_area"] + (P["isl_plateau_area"] if want_plateau else 0.0)
    a_main = ((1.0 - water) * side ** 2 - a_volc * (0.7 if joined else 1.0) - other) * P["isl_drown"]
    n_se = g.uniform(P["isl_se_min"], P["isl_se_max"])

    m, c, main_land = _place_main_island(X, Y, nz, C, side, a_main, n_se, vol, v, joined, r_out, a_volc, g, P)
    phi, La, Lb, cm, cv = m["phi"], c["La"], c["Lb"], c["cm"], c["cv"]
    a, b, dv = c["a"], c["b"], c["dv"]

    d_edge = _edge_dist(X, Y, side)
    sat_land, sat_u, sat_plain, sats, plateau, nz_s, nz_u = _place_satellites(
        nc, dxc, X, Y, nz, cm, main_land, d_edge, dv, vol, r_out, want_plateau, gs, gp, gv, P
    )

    pm = plateau["mask"] if plateau is not None else np.zeros((nc, nc), bool)
    ocean = ~(main_land | sat_land | pm)
    # Keep all land clear of the map edges along a wavy margin.
    margin = P["isl_edge_margin"]
    if P["isl_edge_wave"] > 0:
        # Area-neutral multi-scale wavy edge boundary centered near isl_edge_keep + 35 m
        # (never saturates flat like clip(nz, -1, 1); keeps >= 0.65 * isl_edge_keep of sea).
        wave = (
            70.0 * np.tanh(0.8 * nz)
            + 120.0 * np.tanh(1.1 * nz_s)
            + 55.0 * np.tanh(1.2 * nz_u)
        )
        ocean |= d_edge < np.maximum(
            0.65 * P["isl_edge_keep"],
            P["isl_edge_keep"] + 35.0 + P["isl_edge_wave"] * wave,
        )
    else:
        ocean |= d_edge < np.maximum(0.55 * margin, P["isl_edge_keep"] + 50.0 + 60.0 * (1.0 + np.clip(nz, -1.0, 1.0)))
    land = ~ocean
    dist_in = ndimage.distance_transform_edt(land) * dxc

    rz = _build_ridge_and_zones(
        nc, dxc, a, b, phi, Lb, m["psi"], vol, joined, main_land, sat_land, sat_plain,
        pm, plateau, dist_in, g, gn, gr, gv, int(seeds[5]), P,
    )
    U, K, h0, mtn, kd, s_c, plat = _build_uplift_and_rock(
        nc, dxc, X, Y, phi, ocean, main_land, sat_land, sat_u, pm, plateau, dist_in, rz, gu, P
    )

    if vol:
        assert v is not None
        v.update(
            cx=float(cv[0]),
            cy=float(cv[1]),
            joined=joined,
            strait=float(m["strait"]),
            u=(float(c["u"][0]), float(c["u"][1])),
        )
    zones: dict[str, Any] = {
        "hill": rz["hill"],
        "mtn": mtn,
        "plat": plat,
        "karst": np.zeros_like(rz["hill"]),
        "dist_in": dist_in,
        "kd": kd,
        "s_c": s_c,
        "plain": rz["plain"],
        "spine": rz["spine"],
        "d_sp": rz["d_sp"],
        "low": rz["low"],
        "endlow": rz["endlow"] * main_land,
        "main_land": main_land,
        "sat_land": sat_land,
        "volcano": v,
        "plateau": plateau,
        "sats": sats,
        "main": dict(cx=float(cm[0]), cy=float(cm[1]), phi=phi, La=La, Lb=Lb, sig=rz["sig"], bend=m["bend"]),
        "ridge": dict(
            ends=rz["ends"],
            lo_end=rz["lo_end"],
            hi_end=rz["hi_end"],
            level=rz["level"],
            round=rz["has_round"],
            lo_m=rz["lo_end"] * rz["L_lo"],
            hi_m=rz["hi_end"] * rz["L_hi"],
            L_lo=rz["L_lo"],
            L_hi=rz["L_hi"],
            crest_max=float(gr.uniform(P["ridge_crest_max_min"], P["ridge_crest_max_max"])),
        ),
    }
    return ocean, U, K, h0, zones
