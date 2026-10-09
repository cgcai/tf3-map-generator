"""Major rivers: selection, graded corridors, centrelines and carving
below the 0 m water plane."""
import math

import numpy as np
from scipy import ndimage, special
from scipy.spatial import cKDTree

from . import xp
from .common import PX_FINE, UPSAMPLE, log
from .coast import fp_profile, sea_geodesic
from .kernels import main_donor
from .noise import smoothstep

SEA_RUN = 300.0     # the centreline starts this far (m) out to sea from the coarse mouth ...
HEAD_RUN = 1000.0   # ... and ends this far past the head of the wet reach (the creek above it)
BED_P = 1.6         # underwater bank shape: depth ~ 1 - t^BED_P from the core edge to the water line
BANK_EXT = 40.0     # the cut continues this far (m) past the bank top, still rising


def _cut_loops(ys, xs, dx, r_m, ratio, ok=None):
    """Indices of a path with its loops cut off: wherever the path returns
    within r_m of an earlier point after travelling more than `ratio` times
    the straight distance, it takes the shortcut (an oxbow cutoff), if
    ok(i, j) allows it. D8 paths over near-flat valley floors wander and
    hook; true meanders are added later where the floodplain is wide."""
    pts = np.column_stack([ys, xs]).astype(np.float64)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ys), np.diff(xs)))])
    tree = cKDTree(pts)
    keep, i = [], 0
    while i < len(pts):
        keep.append(i)
        nb = np.array(tree.query_ball_point(pts[i], r_m / dx), int)
        nb = nb[nb > i + 1]
        if nb.size:
            d = np.hypot(*(pts[nb] - pts[i]).T)
            nb = np.sort(nb[s[nb] - s[i] > ratio * np.maximum(d, 1.0)])[::-1]
            if ok is not None:
                nb = nb[[ok(i, int(j)) for j in nb]] if nb.size else nb
        i = int(nb[0]) if nb.size else i + 1
    return np.array(keep)


def _densify(ys, xs, *vals):
    """Fill the straight gaps a cutoff left in a cell path (8-connected
    again); values along a gap are interpolated between its ends."""
    oy, ox, ov = [ys[:1]], [xs[:1]], [[v[:1]] for v in vals]
    for k in range(1, len(ys)):
        n = int(max(abs(ys[k] - ys[k - 1]), abs(xs[k] - xs[k - 1])))
        f = np.arange(1, n + 1) / max(n, 1)
        oy.append(np.round(ys[k - 1] + (ys[k] - ys[k - 1]) * f).astype(ys.dtype))
        ox.append(np.round(xs[k - 1] + (xs[k] - xs[k - 1]) * f).astype(xs.dtype))
        for o, v in zip(ov, vals):
            o.append(v[k - 1] + (v[k] - v[k - 1]) * f)
    return (np.concatenate(oy), np.concatenate(ox)) + tuple(np.concatenate(o) for o in ov)


def select_rivers(h, ocean, A, rcv, dxc, P):
    """The largest rivers that reach the sea (mouths at least river_sep
    apart), each traced up its main stem. Returns a list of dicts with the
    coarse path (mouth first), distance s from the mouth (m), drainage area
    and the graded floodplain profile z_fp(s)."""
    nc = h.shape[0]
    Af = A.ravel()
    ocf = ocean.ravel()
    outlets = np.where(~ocf & ocf[rcv])[0]
    outlets = outlets[np.argsort(-Af[outlets])]
    donor = main_donor(rcv, Af)
    rivers = []
    for o in outlets:
        if Af[o] < P["river_a_min"] or len(rivers) >= P["n_rivers"]:
            break
        oy, ox = divmod(int(o), nc)
        if any(math.hypot(oy - r["ys"][0], ox - r["xs"][0]) * dxc < P["river_sep"] for r in rivers):
            continue
        path = [o]
        c = o
        while donor[c] >= 0 and Af[donor[c]] >= P["river_a_stop"]:
            c = donor[c]
            path.append(c)
        path = np.array(path)
        ys, xs = np.divmod(path, nc)
        keep = _cut_loops(ys, xs, dxc, P.get("river_loop_r", 160.0), P.get("river_loop_ratio", 2.5))
        ys, xs, Ap = ys[keep], xs[keep], Af[path[keep]]

        # wide detours across open plain (a D8 path skirting a delta's edge
        # or an old bay outline) are cut too, but never through higher ground
        def flat(i, j):
            n = int(max(abs(ys[j] - ys[i]), abs(xs[j] - xs[i]))) + 1
            ly = np.round(np.linspace(ys[i], ys[j], n)).astype(int)
            lx = np.round(np.linspace(xs[i], xs[j], n)).astype(int)
            return (not ocean[ly, lx].any()
                    and h[ly, lx].max() <= max(h[ys[i], xs[i]], h[ys[j], xs[j]]) + P.get("river_detour_dh", 3.0))
        keep = _cut_loops(ys, xs, dxc, P.get("river_detour_r", 1000.0), P.get("river_detour_ratio", 2.2), flat)
        ys, xs, Ap = _densify(ys[keep], xs[keep], Ap[keep].astype(np.float64))
        path = ys * nc + xs
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ys), np.diff(xs)) * dxc)])
        if s[-1] < P["river_min_len"]:
            continue
        # graded floodplain over the wet reach and a short pinned reach upstream
        L_w = min(P["river_wet_frac"] * s[-1], P["river_wet_max"])
        L_pin = min(L_w + P["river_pin_extra"], s[-1])
        z_fp = fp_profile(s, L_w, P)
        rivers.append({"ys": ys, "xs": xs, "s": s, "A": Ap, "h_nat": h.ravel()[path].copy(),
                       "L_w": L_w, "L_pin": L_pin, "z_fp": z_fp})
    return rivers

def river_corridors(shape, ocean, rivers, dxc, P):
    """Pinned floodplain corridors around the lower courses: a band whose
    half-width grows with drainage area, held at the graded profile."""
    on_path = np.zeros(shape, bool)
    zmap = np.zeros(shape)
    wmap = np.zeros(shape)
    for r in rivers:
        k = r["s"] <= r["L_pin"]
        on_path[r["ys"][k], r["xs"][k]] = True
        zmap[r["ys"][k], r["xs"][k]] = r["z_fp"][k]
        wmap[r["ys"][k], r["xs"][k]] = np.clip(P["fp_w"] * np.sqrt(r["A"][k] / 1e6), P["fp_w_min"], P["fp_w_max"])
    if not on_path.any():
        return np.zeros(shape, bool), np.zeros(shape)
    d, (iy, ix) = ndimage.distance_transform_edt(~on_path, return_indices=True)
    pinned = (d * dxc <= wmap[iy, ix]) & ~ocean
    return pinned, zmap[iy, ix]

def _cross_section(s, width, L_w, P, d0=None):
    """Channel cross-section along a centreline: bed and bank-top levels
    (m), half water width (m), bank slope at the water line (m/m) and the
    reach of the bank top from the centre line (m). The bed is deepest at
    the mouth (river_depth), shallows linearly to river_depth_head at the
    head of the wet reach and ends there over a short taper. The bank top
    is the graded floodplain, which rises upstream; the banks steepen
    upstream from river_bank_slope_lo to _hi, so the river runs between low
    sandy banks on the delta and between high steep ones in its upper
    course. Above the water the channel goes on as a shallow creek
    (river_creek_depth below the floodplain, rising to it over HEAD_RUN;
    carve_rivers lowers the valley floor round the water's head into a
    gentle bowl so there is no dry trench), it narrows to
    a few metres and its sides ease to river_creek_slope, a small V-shaped
    valley rather than a dry trench."""
    d0 = P.get("river_depth", 5.0) if d0 is None else d0
    d1 = min(P.get("river_depth_head", 1.5), d0)
    tp = P.get("river_head_taper", 300.0)
    depth = d1 + (d0 - d1) * (1.0 - np.clip(s / L_w, 0.0, 1.0))
    bank = fp_profile(s, L_w, P)
    wet = smoothstep(L_w + 0.25 * tp, L_w - 0.75 * tp, s)
    bed = 0.6 - (depth + 0.6) * wet
    # the creek above the water: incision below the floodplain shrinking
    # from the full bank height to 1 m
    u = np.clip((s - L_w) / HEAD_RUN, 0.0, 1.0)
    inc0 = min(float(fp_profile(np.array([L_w]), L_w, P)[0]) - 0.6, P.get("river_creek_depth", 2.0))
    creek = bank - inc0 * (1.0 - u) ** 1.5
    bed = np.where(s > L_w, np.maximum(bed, creek), bed)
    lo, hi = P["river_bank_slope_lo"], P["river_bank_slope_hi"]
    S = lo + (hi - lo) * smoothstep(0.1 * L_w, 0.9 * L_w, s)
    v = smoothstep(L_w, L_w + 300.0, s)
    S = S + (P.get("river_creek_slope", 0.35) - S) * v
    hw = 0.5 * width * (1.0 - 0.65 * smoothstep(L_w, L_w + 400.0, s))
    reach = hw + 2.0 * np.maximum(bank - np.maximum(bed, 0.0), 0.0) / S
    return bed, bank, hw, S, reach


def _bank_profile(X, d, bed, bank, hw, S, core_frac):
    """Height at distance d (m) from the centre line for a cross-section
    (per pixel arrays, backend module X). Under water the bed rises from a
    flat core as 1 - t^BED_P, reaching the water line (or, on a dry creek
    bed, the bed's edge) with slope S; above it the bank keeps slope S at
    the water's edge (no flat shelf there, which the game paints as beach)
    and rounds off to the bank top over 2 rise / S; past the top the cut
    continues rising at S, so it meets higher ground without a step."""
    z_w = X.maximum(bed, 0.0)
    rise = X.maximum(bank - z_w, 0.0)
    ra = X.maximum(2.0 * rise / S, PX_FINE)
    core = X.maximum(hw - BED_P * (z_w - bed) / S, core_frac * hw)
    t = X.clip((d - core) / X.maximum(hw - core, 1e-3), 0.0, 1.0)
    under = bed + (z_w - bed) * t ** BED_P
    u = X.clip((d - hw) / ra, 0.0, 1.0)
    above = z_w + rise * (1.0 - (1.0 - u) ** 2) + S * X.maximum(d - hw - ra, 0.0)
    return X.where(d <= hw, under, above)

def _smooth_min(a, win):
    """A smooth lower envelope of `a` over windows of `win` samples."""
    return ndimage.gaussian_filter1d(ndimage.minimum_filter1d(a, win, mode='nearest'), win / 4.0, mode='nearest')

def _sine_generated(ua, lam, rng, P):
    """Sine-generated meander train (Langbein & Leopold 1966) with a mild
    Kinoshita skew: the channel's direction relative to the valley axis is
    theta = om sin(phi) + om^3 (js cos 3phi - jf sin 3phi), the phase phi
    advancing 2 pi per arc wavelength (valley wavelength lam(u) times the
    sinuosity 1/J0(om)). Wavelength (8-16 channel widths) and om vary
    randomly from bend to bend, and om fades to ~0 over occasional runs of
    bends (nearly straight reaches). Returns down-valley distance u and
    lateral offset w (m) of points 1/64 bend apart, with the lateral drift
    of unequal bends removed, and the positions and amplitudes (m) of the
    bend apexes."""
    om0 = P.get("meander_omega", 0.85)
    om_max = P.get("meander_omega_max", 1.15)
    M = 64
    V = ua[-1]
    nb = int(V / (0.25 * lam.min())) + 8

    def corr(sd_bends):   # unit-variance noise per bend, correlated over sd_bends
        z = ndimage.gaussian_filter1d(rng.standard_normal(nb), sd_bends)
        return z / (z.std() + 1e-12)

    bc = np.arange(nb) + 0.5
    c = np.arange(nb * M + 1) / M
    # per bend: amplitude (om), wavelength, skew; om fades over runs of bends
    straight = 0.05 + 0.95 * smoothstep(-1.3, -0.3, corr(2.5))
    z = 0.9 * rng.standard_normal(nb) + 0.45 * corr(2.0)
    om = np.clip(om0 * np.interp(c, bc, np.exp(P.get("meander_omega_sd", 0.3) * z) * straight), 0.0, om_max)
    lm = np.interp(c, bc, rng.uniform(8.0, 16.0, nb) / 12.0)
    js = np.interp(c, bc, rng.uniform(-1.0, 1.0, nb) / 16.0)
    jf = rng.uniform(0.0, 1.0) / 64.0
    phi = rng.uniform(0.0, 2 * np.pi) + np.pi * c
    th = om * np.sin(phi) + om ** 3 * (js * np.cos(3 * phi) - jf * np.sin(3 * phi))
    cs, sn = np.cos(th), np.sin(th)
    arc = lm / (2 * M * special.j0(om))        # arc length per step, in valley wavelengths
    u = np.zeros(c.size)
    for _ in range(4):                         # lam depends on u: fixed-point iteration
        ds = arc * np.interp(u, ua, lam)
        u = np.concatenate([[0.0], np.cumsum(0.5 * (cs[1:] + cs[:-1]) * ds[:-1])])
    w = np.concatenate([[0.0], np.cumsum(0.5 * (sn[1:] + sn[:-1]) * ds[:-1])])
    # apexes are where the channel runs parallel to the valley; centre the
    # train on the midpoints between successive apexes
    ap = np.nonzero(np.sign(th[1:]) != np.sign(th[:-1]))[0]
    if ap.size < 2:
        return u, w * 0.0, np.array([0.0, u[-1]]), np.ones(2)
    ug = np.arange(0.0, u[-1], PX_FINE)
    mid = np.interp(ug, 0.5 * (u[ap[1:]] + u[ap[:-1]]), 0.5 * (w[ap[1:]] + w[ap[:-1]]))
    w = w - np.interp(u, ug, ndimage.gaussian_filter1d(mid, 0.3 * np.median(lam) / PX_FINE, mode='nearest'))
    end = min(np.searchsorted(u, V) + 1, u.size)
    return u[:end], w[:end], u[ap], np.abs(w[ap])

def river_centerline(r, rng, P):
    """Fine-grid centreline of a river's wet reach. The coarse D8 path is
    resampled and smoothed into a valley axis; the channel wanders around it
    with a lateral offset (along the axis normal, as a function of the
    down-valley distance) made of
    - mild irregular wandering: smooth noise over several channel widths,
    - a sine-generated meander train (wavelength ~meander_lambda channel
      widths) only where the corridor is wide compared with the channel
      (free meandering on broad floodplains, none in confined valleys).
    Offsets stay inside the room left in the corridor and well inside tight
    valley bends; they fade out in the estuary and towards the head.
    Returns y, x (fine px, from out at sea to past the head, 1 px apart),
    s (m from the mouth along the valley), water width (m), corridor
    half-width (m)."""
    L_w = r["L_w"]
    L_e = P["estuary_len"]
    s_end = L_w + HEAD_RUN
    lam_k = P.get("meander_lambda", 12.0)

    def base_width(A):
        return np.maximum(P["river_w_min"], P["river_w_coef"] * np.sqrt(A / 1e6))
    k = r["s"] <= s_end
    # axis smoothing grows with the meander wavelength so that the axis
    # curves gently compared with the meander amplitude
    sig = min(max(P["river_smooth"], P.get("meander_axis_smooth", 0.25) * lam_k * float(np.median(base_width(r["A"][k])))),
              P.get("river_smooth_max", 100.0))
    sig_est = max(sig, P.get("estuary_axis_max", 250.0))
    pad = 3.0 * sig_est
    k = r["s"] <= s_end + pad
    ys = r["ys"][k] * float(UPSAMPLE)
    xs = r["xs"][k] * float(UPSAMPLE)
    s0 = r["s"][k]
    A = r["A"][k]
    # corridor half-width: per path cell if the river carries one, else from A
    wf = np.asarray(r["w_fp"], float)[k] if "w_fp" in r else \
        np.clip(P["fp_w"] * np.sqrt(A / 1e6), P["fp_w_min"], P["fp_w_max"])
    # run straight out to sea along the initial direction
    if len(ys) > 3:
        dy, dx = ys[0] - ys[3], xs[0] - xs[3]
        ln = math.hypot(dy, dx) + 1e-9
        ext = np.arange((SEA_RUN + pad) / PX_FINE, 0, -2.0)
        ys = np.concatenate([ys[0] + dy / ln * ext, ys])
        xs = np.concatenate([xs[0] + dx / ln * ext, xs])
        s0 = np.concatenate([-ext * PX_FINE, s0])
        A = np.concatenate([np.full(ext.size, A[0]), A])
        wf = np.concatenate([np.full(ext.size, wf[0]), wf])
    # valley axis: uniform resampling at 1 px, then smoothing; in the
    # estuary funnel the smoothing grows with the channel width there, so a
    # wide channel does not follow small wiggles of the coarse path
    st = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ys), np.diff(xs)))])
    t = np.arange(0.0, st[-1], 1.0)
    py, px = np.interp(t, st, ys), np.interp(t, st, xs)
    s = np.interp(t, st, s0)
    A = np.interp(t, st, A)
    L_b = max(L_e, P.get("estuary_frac", 0.3) * L_w)
    wb_p = base_width(A)
    w_est = wb_p + P.get("estuary_k", 1.5) * float(wb_p[np.argmin(np.abs(s))]) * np.exp(-np.maximum(s, 0) / L_b)
    sig_s = np.clip(P.get("estuary_axis_smooth", 1.5) * w_est, sig, sig_est)
    sigs = sig * 2.0 ** np.arange(int(np.ceil(np.log2(sig_est / sig))) + 1)
    lev = np.clip(np.log2(sig_s / sig), 0.0, len(sigs) - 1.0)
    j0 = np.minimum(lev.astype(int), len(sigs) - 2) if len(sigs) > 1 else np.zeros(lev.size, int)
    fj = lev - j0
    ay, ax = np.zeros_like(py), np.zeros_like(px)
    for j, sj in enumerate(sigs):
        wj = np.where(j0 == j, 1.0 - fj, 0.0) + np.where(j0 + 1 == j, fj, 0.0)
        if len(sigs) == 1:
            wj = np.ones_like(py)
        if wj.any():
            ay += wj * ndimage.gaussian_filter1d(py, sj / PX_FINE, mode='nearest')
            ax += wj * ndimage.gaussian_filter1d(px, sj / PX_FINE, mode='nearest')
    w_fp = np.interp(t, st, wf)
    k = (s >= -SEA_RUN) & (s <= s_end)
    # how far smoothing moved the axis off the corridor's centre line (m)
    dev = cKDTree(np.column_stack([py, px])).query(np.column_stack([ay[k], ax[k]]))[0] * PX_FINE
    ay, ax, s, A, w_fp = ay[k], ax[k], s[k], A[k], w_fp[k]
    ua = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ay), np.diff(ax)))]) * PX_FINE
    ty, tx = np.gradient(ay), np.gradient(ax)
    tl = np.hypot(ty, tx) + 1e-12
    ny, nx = tx / tl, -ty / tl
    kap = np.gradient(np.unwrap(np.arctan2(ty, tx)), ua)        # axis curvature (1/m)
    wb = base_width(A)
    # Water width: the regime width of the river (wb ~ sqrt(A)), narrowing
    # to a creek over the top of the wet reach, plus a funnel-shaped
    # estuary converging exponentially upstream from the mouth (with one
    # water plane the whole wet reach is tidal water) and some irregularity
    # over a few channel widths.
    wb0 = float(wb[np.argmin(np.abs(s))])
    hf = P.get("river_head_w", 0.5)
    head = hf + (1.0 - hf) * smoothstep(L_w, (1.0 - P.get("river_head_frac", 0.25)) * L_w, s)
    wrng = np.random.default_rng(int(r["s"][-1]) + 7919)        # own stream: the meanders stay as they were
    xw = np.concatenate([[0.0], np.cumsum(np.diff(ua) / wb[1:])])
    gw = np.arange(0.0, xw[-1] + 1.0, 0.25)
    nzw = ndimage.gaussian_filter1d(wrng.standard_normal(gw.size), 6.0 / 0.25)
    irr = 1.0 + P.get("river_w_noise", 0.1) * np.interp(xw, gw, nzw / (nzw.std() + 1e-12))
    est = P.get("estuary_k", 1.5) * wb0 * np.exp(-np.maximum(s, 0) / L_b)
    wch = wb * head + est                                      # channel width without the irregularity
    width = wch * np.clip(irr, 0.7, 1.3)
    # meander wavelength from the channel width, so bends in the estuary
    # funnel are as much wider as the channel is (no string of beads)
    lam = lam_k * wch

    # room for meandering: the bank top must stay inside the corridor, and
    # offsets stay well inside the radius of tight valley bends
    reach = _cross_section(s, width, L_w, P)[4]
    edge = np.maximum(0.5 * width + P.get("meander_margin", 15.0), np.minimum(reach, 0.5 * width + 60.0))
    room = np.clip(np.minimum(w_fp - edge - dev, 0.7 / (np.abs(kap) + 1e-9)), 0.0, None)
    # meanders and wandering fade out in the mouth of the estuary funnel
    # (tidal mouths run straight) and towards the head
    fade = (smoothstep(0.25 * L_e, 1.25 * L_e, s) * smoothstep(2.4, 1.6, wch / (wb * head))
            * smoothstep(L_w + 200.0, L_w - max(600.0, 2.0 * lam[-1]), s))
    du = ua[-1] / (ua.size - 1)
    win = max(3, int(np.median(lam) / du))
    env = np.minimum(_smooth_min(room, win), room) * fade
    # wandering: smooth noise over distance in channel widths, std a_w (m)
    xi = np.concatenate([[0.0], np.cumsum(np.diff(ua) / wb[1:])])
    g = np.arange(0.0, xi[-1] + 1.0, 0.25)
    nz = ndimage.gaussian_filter1d(rng.standard_normal(g.size), P.get("wander_len", 3.5) / 0.25)
    a_w = np.minimum(P.get("wander_amp", 1.0) * wb, 0.4 * env)
    wander = np.interp(xi, g, nz / (nz.std() + 1e-12)) * a_w
    # free meanders only where the corridor is wide compared with the channel,
    # and none smaller than about a channel width (no little wiggles)
    conf = smoothstep(P.get("meander_conf_lo", 3.5), P.get("meander_conf_hi", 7.0), env / wch)
    env_m = np.maximum(env - 2.5 * a_w, 0.0) * conf
    env_m *= smoothstep(0.75, 1.5, env_m / wch)

    u, w, u_ap, a_ap = _sine_generated(ua, lam, rng, P)
    f = np.minimum(1.0, env_m / (np.interp(ua, u_ap, a_ap) + 1e-6))
    f = _smooth_min(f, max(3, win // 2))
    w = w * np.interp(u, ua, f) + np.interp(u, ua, wander)
    w = np.clip(w, -np.interp(u, ua, room), np.interp(u, ua, room))

    # onto the axis, then resampled at 1 px
    my, mx = np.interp(u, ua, ny), np.interp(u, ua, nx)
    ml = np.hypot(my, mx) + 1e-12
    y = np.interp(u, ua, ay) + w / PX_FINE * my / ml
    x = np.interp(u, ua, ax) + w / PX_FINE * mx / ml
    st = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(y), np.diff(x)))])
    k = np.concatenate([[True], np.diff(st) > 1e-9])
    y, x, u, st = y[k], x[k], u[k], st[k]
    t = np.arange(0.0, st[-1], 1.0)
    uu = np.interp(t, st, u)
    return (np.interp(t, st, y), np.interp(t, st, x), np.interp(uu, ua, s),
            np.interp(uu, ua, width), np.interp(uu, ua, w_fp))

def _reach_sea(y, x, s, width, L_w, ocean, sea, P, name):
    """Make a river's wet channel touch the fine-grid sea mask. If it never
    does, join it to the nearest sea pixel with a smooth cubic Hermite reach
    leaving the channel where that is shortest (with a preference for the
    mouth); then cut the channel back to where it first meets the sea so no
    channel is cut into the sea floor beyond. `sea` caches the nearest-sea
    transform across rivers."""
    n = ocean.shape[0]

    def wet_in_sea(y, x, s, width):
        iy = np.clip(np.round(y).astype(int), 0, n - 1)
        ix = np.clip(np.round(x).astype(int), 0, n - 1)
        wet = _cross_section(s, width, L_w, P)[0] < 0
        return iy, ix, wet, ocean[iy, ix] & wet
    iy, ix, wet, hit = wet_in_sea(y, x, s, width)
    if not wet.any():
        return y, x, s, width, s[0]
    if not sea:
        sea.extend(_nearest_sea(ocean))
    d, oy, ox = sea
    gy, gx = -np.gradient(ndimage.gaussian_filter1d(y, 4.0)), -np.gradient(ndimage.gaussian_filter1d(x, 4.0))
    s_brk = min(0.35 * L_w, P.get("river_break_s", 2500.0))
    ds = d[iy, ix] * PX_FINE
    if hit.any():
        c = np.nonzero(hit & (s <= s_brk))[0]
        jc = int((c if c.size else np.nonzero(hit)[0]).max())
        j = None
    else:
        # leave where the sea is close, ahead rather than behind, near the mouth
        ey, ex = oy[iy, ix] - y, ox[iy, ix] - x
        cos_a = (gy * ey + gx * ex) / (np.hypot(gy, gx) * np.hypot(ey, ex) + 1e-12)
        cost = np.where(wet, ds * (2.0 - cos_a) + 0.25 * np.abs(s), np.inf)
        j = jc = int(np.argmin(cost))
    # Near its mouth, a channel that runs on along the shore breaks through
    # to the sea where it first comes close; the stretch below would leave a
    # strip, or an island, of land between river and sea.
    idx = np.arange(len(s))
    brk = (wet & (idx > jc) & (s <= s_brk) & (ds - 0.5 * width < P.get("river_break_gap", 200.0))
           & ((idx - jc) * PX_FINE > 2.0 * ds + 150.0))
    if brk.any():
        j = int(np.nonzero(brk)[0].max())
        log(f"  {name}: breaks through to the sea {ds[j]:.0f} m away instead of running "
            f"{(j - jc) * PX_FINE:.0f} m along the shore")
    if j is not None:
        p0 = np.array([y[j], x[j]])
        p1 = np.array([oy[iy[j], ix[j]], ox[iy[j], ix[j]]], float)
        e1 = p1 - p0
        L = float(np.hypot(*e1)) + 1e-9
        e1 /= L
        t0 = np.array([gy[j], gx[j]])
        t0 /= np.hypot(*t0) + 1e-12
        if t0 @ e1 < 0:                         # no hook back inland
            t0 -= (t0 @ e1) * e1
            t0 /= np.hypot(*t0) + 1e-12
        m0 = L * max(0.5, float(t0 @ e1))       # turn earlier if the sea lies to the side
        tt = np.linspace(0.0, 1.0, int(4 * L) + 8)[:, None]
        seg = ((2 * tt ** 3 - 3 * tt ** 2 + 1) * p0 + (tt ** 3 - 2 * tt ** 2 + tt) * m0 * t0
               + (3 * tt ** 2 - 2 * tt ** 3) * p1 + (tt ** 3 - tt ** 2) * L * e1)
        sl = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))])
        tq = np.append(np.arange(1.0, sl[-1], 1.0), sl[-1])[::-1]
        y = np.concatenate([np.interp(tq, sl, seg[:, 0]), y[j:]])
        x = np.concatenate([np.interp(tq, sl, seg[:, 1]), x[j:]])
        s = np.concatenate([s[j] - tq * PX_FINE, s[j:]])
        width = np.concatenate([np.full(tq.size, width[j]), width[j:]])
        log(f"  {name}: channel joined to the sea by a {sl[-1] * PX_FINE:.0f} m reach")
        iy, ix, wet, hit = wet_in_sea(y, x, s, width)
    # cut back to the first contact with the sea coming down from the head
    c = np.nonzero(hit & (s <= s_brk))[0]
    if c.size == 0:
        c = np.nonzero(hit)[0]
    j = c.max() if c.size else 0
    return y[j:], x[j:], s[j:], width[j:], s[j]

@xp.stage
def _nearest_sea(ocean):
    """Distance (px) to the nearest sea pixel and its row and column."""
    d, ind = xp.edt(~xp.dev(ocean), return_indices=True)
    return xp.host(d), xp.host(ind[0]), xp.host(ind[1])

def _estuary(y, x, s, width, ocean, P):
    """If a river meets the sea through water narrower than itself (a thin
    ria arm), continue its channel along the middle of that arm to broad
    water, so the arm becomes the river's estuary and the junction a bend
    instead of a right angle. Returns the extended centreline."""
    n = ocean.shape[0]
    w = float(width[0])
    cy, cx = int(round(y[0])), int(round(x[0]))
    R = int(P.get("estuary_reach", 2000.0) / PX_FINE)
    y0, y1, x0, x1 = max(0, cy - R), min(n, cy + R + 1), max(0, cx - R), min(n, cx + R + 1)
    oc = ocean[y0:y1, x0:x1]
    if not oc.any():
        return y, x, s, width
    dl = ndimage.distance_transform_edt(oc) * PX_FINE           # distance to land
    broad = oc & (dl >= max(0.6 * w, 40.0))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    near = np.hypot(yy - cy, xx - cx) * PX_FINE < 1.5 * w
    if (broad & near).any():
        return y, x, s, width                                  # opens onto broad water already
    d_oc, (iy, ix) = ndimage.distance_transform_edt(~oc, return_indices=True)
    sy, sx = iy[cy - y0, cx - x0], ix[cy - y0, cx - x0]        # nearest sea pixel to the mouth
    g = sea_geodesic(oc, 4.0 * np.exp(-dl / 30.0), np.array([sy * oc.shape[1] + sx], np.int64),
                     PX_FINE, 1.0)                              # the middle of channels is cheap
    gb = np.where(broad, g, np.inf)
    k = int(np.argmin(gb))
    if not np.isfinite(gb.flat[k]):
        return y, x, s, width
    py, px = divmod(k, oc.shape[1])
    path = []
    for _ in range(4 * R):
        path.append((py, px))
        best = (g[py, px], py, px)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                qy, qx = py + dy, px + dx
                if 0 <= qy < oc.shape[0] and 0 <= qx < oc.shape[1] and g[qy, qx] < best[0]:
                    best = (g[qy, qx], qy, qx)
        if best[1:] == (py, px):
            break
        py, px = best[1], best[2]
    path = np.array(path, np.float64) + [y0, x0]               # from broad water to the mouth
    ey = np.concatenate([path[:, 0], y])
    ex = np.concatenate([path[:, 1], x])
    seg = np.hypot(np.diff(path[:, 0], append=y[0]), np.diff(path[:, 1], append=x[0]))
    es = np.concatenate([s[0] - np.cumsum(seg[::-1])[::-1] * PX_FINE, s])
    ew = np.concatenate([np.full(len(path), w), width])
    # round off the junction, then resample at 1 px
    sig = max(2.0, 0.6 * w / PX_FINE)
    ey = ndimage.gaussian_filter1d(ey, sig, mode='nearest')
    ex = ndimage.gaussian_filter1d(ex, sig, mode='nearest')
    st = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ey), np.diff(ex)))])
    t = np.arange(0.0, st[-1], 1.0)
    log(f"  river mouth on a narrow arm: estuary continued {len(path) * PX_FINE:.0f} m to broad water")
    return np.interp(t, st, ey), np.interp(t, st, ex), np.interp(t, st, es), np.interp(t, st, ew)


def carve_rivers(h, ocean, rivers, rng, P):
    """Cut the wet reaches below the 0 m water plane: a channel with a flat
    core and banks rising to the floodplain level, deepest at the mouth and
    shallowing upstream. Each channel is made to reach the fine-grid sea
    mask `ocean`, and every carved below-0 pixel is checked to be connected
    to it."""
    n = h.shape[0]
    mark = np.zeros(h.shape, bool)
    idx_map = np.full(h.shape, -1, np.int32)
    attr, rid = [], []          # per centreline sample (see _carve); river index
    mouths = []                 # per river: mouth pixel (y, x) and water width there (m)
    heads = []                  # per river: water's head (y, x), upstream direction, floodplain level
    sea = []
    base = 0
    for i, r in enumerate(rivers):
        y, x, s, width, _ = river_centerline(r, rng, P)
        y, x, s, width, s_c = _reach_sea(y, x, s, width, r["L_w"], ocean, sea, P, f"river {i}")
        y, x, s, width = _estuary(y, x, s, width, ocean, P)
        # A river is no deeper than the bay it drains into (median depth of
        # the sea within ~1 km of its mouth), shallowing upstream from there.
        cy = int(np.clip(round(y[0]), 0, n - 1))
        cx = int(np.clip(round(x[0]), 0, n - 1))
        rb = int(1000.0 / PX_FINE)
        bay = h[max(0, cy - rb):cy + rb + 1, max(0, cx - rb):cx + rb + 1]
        bayoc = ocean[max(0, cy - rb):cy + rb + 1, max(0, cx - rb):cx + rb + 1]
        bay_depth = float(np.median(-bay[bayoc])) if bayoc.any() else P["river_depth"]
        bed, bank, hw, S, _ = _cross_section(s, width, r["L_w"], P,
                                             d0=float(np.clip(bay_depth, 1.0, P["river_depth"])))
        # The channel's last stretch rises to the depth of the water right
        # at the mouth, so it blends into the shelf (a natural mouth bar) or
        # stays deep into a harbour, instead of ending in a deep pit.
        rr = int(60.0 / PX_FINE)
        win = h[max(0, cy - rr):cy + rr + 1, max(0, cx - rr):cx + rr + 1]
        winoc = ocean[max(0, cy - rr):cy + rr + 1, max(0, cx - rr):cx + rr + 1]
        sea_bed = float(np.median(win[winoc])) if winoc.any() else -P["shelf_z0"]
        t = smoothstep(s_c, s_c + P.get("river_mouth_fade", 400.0), s)
        bed = np.minimum(bed, 0.0) * t + min(sea_bed, -0.3) * (1.0 - t)
        # bends: curvature vector (towards the inside) and tightness
        # (width / radius); the outer bank is cut steep, the inner one is a
        # gentle point bar
        sg = max(6.0, 1.5 * float(np.median(width)) / PX_FINE)        # bends, not wiggles
        sy, sx = ndimage.gaussian_filter1d(y, sg, mode='nearest'), ndimage.gaussian_filter1d(x, sg, mode='nearest')
        c2y, c2x = np.gradient(np.gradient(sy)), np.gradient(np.gradient(sx))
        tight = np.clip(P.get("river_bend_k", 1.2) * width / PX_FINE * np.hypot(c2y, c2x) - 0.1, 0.0, 1.0)
        tight = ndimage.gaussian_filter1d(tight, sg, mode='nearest')
        attr.append(np.column_stack((bed, bank, hw, S, y, x, c2y, c2x, tight)))
        rid.append(np.full(len(s), i))
        mouths.append((cy, cx, min(float(width[0]), P.get("funnel_w_max", 90.0))))
        # the water's head: where the bed comes up to the water plane
        up = np.nonzero((s >= 0.8 * r["L_w"]) & (bed >= -0.05))[0]
        if up.size:
            jh = int(up[0])
            j0, j1 = max(jh - 25, 0), min(jh + 25, len(s) - 1)
            ty, tx = y[j1] - y[j0], x[j1] - x[j0]
            tl = math.hypot(ty, tx) + 1e-9
            heads.append((float(y[jh]), float(x[jh]), ty / tl, tx / tl, float(bank[jh])))
        iy = np.clip(np.round(y).astype(int), 0, n - 1)
        ix = np.clip(np.round(x).astype(int), 0, n - 1)
        idx_map[iy, ix] = base + np.arange(len(s))
        mark[iy, ix] = True
        base += len(s)
    del sea
    if not attr:
        return h, 0
    return _carve(h, ocean, mark, idx_map, np.concatenate(attr), np.concatenate(rid), mouths, P, heads)

@xp.stage
def _carve(h, ocean, mark, idx_map, attr, rid, mouths, P, heads=()):
    """Carve the channel cross-sections around the marked centreline pixels
    (idx_map: their sample index into attr = bed, bank, half width, bank
    slope, centre y, x, curvature y, x, bend tightness; rid: river per
    sample), open the mouths and check the water is connected to the sea."""
    X = xp.np
    n = h.shape[0]
    h = xp.dev(h)
    ocean = xp.dev(ocean)
    attr = xp.dev(attr)
    d, (jy, jx) = xp.edt(~xp.dev(mark), return_indices=True)
    k = xp.dev(idx_map)[jy, jx]
    del jy, jx
    d *= PX_FINE
    asym = P.get("river_bend_asym", 0.7)
    bed, bank, hw, S = attr[:, 0], attr[:, 1], attr[:, 2], attr[:, 3]
    reach = hw + 2.0 * X.maximum(bank - X.maximum(bed, 0.0), 0.0) / S * float(np.exp(asym)) + BANK_EXT
    near = d < reach[k] + PX_FINE
    kn = k[near]
    del k
    a = attr[kn]
    py, px = X.nonzero(near)
    inside = (py - a[:, 4]) * a[:, 6] + (px - a[:, 5]) * a[:, 7] > 0
    S_px = a[:, 3] * X.exp(asym * a[:, 8] * X.where(inside, -1.0, 1.0))
    prof = _bank_profile(X, d[near], a[:, 0], a[:, 1], a[:, 2], S_px, P.get("river_core_frac", 0.3))
    del d, a, py, px, inside, S_px
    hn = h[near]
    out = h.copy()
    out[near] = X.minimum(hn, prof)

    # Open each mouth into the sea like a funnel: close the gap between the
    # river's water and the sea around the mouth (instead of a rounded cap
    # touching narrow ria water at one point); the new water takes the
    # depth of the water around it.
    # Where the water ends, the entrenched valley floor comes down to it in
    # a broad, gentle bowl (river_head_grade): the river fades out in a
    # shallow head pool instead of leaving a dry trench above it.
    g_h = P.get("river_head_grade", 0.03)
    for (hy, hx, ty, tx, zb) in heads:
        if zb <= 1.0:
            continue
        R_a = max(300.0, (zb - 0.4) / g_h) / PX_FINE              # upstream reach (px)
        R_d, R_c = 0.6 * R_a, 0.55 * R_a                           # downstream, across
        rr = int(R_a) + 4
        cy, cx = int(round(hy)), int(round(hx))
        y0, y1, x0, x1 = max(0, cy - rr), min(n, cy + rr + 1), max(0, cx - rr), min(n, cx + rr + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        a = (yy - hy) * ty + (xx - hx) * tx
        c = -(yy - hy) * tx + (xx - hx) * ty
        rho = np.sqrt((a / np.where(a > 0, R_a, R_d)) ** 2 + (c / R_c) ** 2)
        win = xp.host(out[y0:y1, x0:x1]).copy()
        # lower the valley floor towards the water, fading to nothing at the
        # rim and on the hillsides (no outline)
        w = (1.0 - smoothstep(0.0, 1.0, rho)) * smoothstep(zb + 8.0, zb + 2.0, win)
        win = np.where(win > 0.4, win - (win - 0.4) * w, win)
        out[y0:y1, x0:x1] = xp.dev(win)

    for (cy, cx, w) in mouths:
        rr = int((1.5 * w + 120.0) / PX_FINE)
        y0, y1, x0, x1 = max(0, cy - rr), min(n, cy + rr + 1), max(0, cx - rr), min(n, cx + rr + 1)
        win = xp.host(out[y0:y1, x0:x1]).copy()        # small window: on the CPU
        wet = win < 0
        rad = max(2, int(0.5 * w / PX_FINE))
        disk = np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad
        closed = ndimage.binary_closing(np.pad(wet, rad), structure=disk)[rad:-rad, rad:-rad]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        add = closed & ~wet & (np.hypot(yy - cy, xx - cx) <= rr)
        # small land patches the funnel now encloses go under water too
        enclosed = ndimage.binary_fill_holes(wet | add) & ~(wet | add)
        lab, nl = ndimage.label(enclosed)
        if nl:
            sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1))
            add |= np.isin(lab, np.where(sizes < 6 * disk.sum())[0] + 1)
        if add.any():
            num = ndimage.gaussian_filter(np.where(wet, win, 0.0), rad)
            den = ndimage.gaussian_filter(wet.astype(np.float64), rad)
            fill = np.minimum(num / np.maximum(den, 1e-6), -0.3)
            win[add] = np.minimum(win[add], fill[add])
            out[y0:y1, x0:x1] = xp.dev(win)

    # every carved below-0 pixel must be connected (8-way) to the open sea
    lab, nl = xp.label((out < 0) | ocean)
    to_sea = X.bincount(lab[ocean], minlength=nl + 1) > 0
    to_sea[0] = False
    carved = (prof < hn) & (prof < 0) & ~ocean[near]
    cut = carved & ~to_sea[lab[near]]
    rk = xp.dev(rid)[kn]
    for i in range(len(mouths)):
        m = rk == i
        if (cut & m).any():
            log(f"  WARNING: river {i}: {int((cut & m).sum()) * PX_FINE ** 2 / 1e6:.3f} of "
                f"{int((carved & m).sum()) * PX_FINE ** 2 / 1e6:.3f} km^2 of carved water not connected to the sea")
    n_wet = int(((out < 0) & ~ocean).sum())
    return xp.host(out), n_wet

def fill_isolated_water(h, ocean):
    """Water (h < 0) not connected (8-way) to the sea is filled to 0.3 m.
    On the active backend (returns a backend array)."""
    X = xp.np
    h = xp.dev(h)
    ocean = xp.dev(ocean)
    water = h < 0
    lab, n = xp.label(water)
    if n == 0:
        return h
    touches = X.zeros(n + 1, bool)
    touches[X.unique(lab[ocean & water])] = True
    touches[0] = False
    iso = water & ~touches[lab]
    h = h.copy()
    h[iso] = 0.3
    return h
