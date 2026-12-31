"""Major rivers: selection, graded floodplain corridors, centrelines and
carving below the 0 m water plane."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage, special
from scipy.spatial import cKDTree

from . import xp
from .common import PX_FINE, UPSAMPLE, log
from .grid_utils import trace_geodesic_path
from .kernels import main_donor, sea_geodesic
from .noise import smoothstep

SEA_RUN: float = 300.0     # centreline starts this far (m) out to sea from the coarse mouth ...
HEAD_RUN: float = 80.0     # ... and ends this far past the water's end (the channel closes)
BED_P: float = 1.6         # underwater bank shape: depth ~ 1 - t^BED_P from core edge to waterline
BANK_EXT: float = 40.0     # cut continues this far (m) past the bank top, still rising

# Column indices into the per-sample attribute matrix passed to `_carve`.
_COL_BED = 0
_COL_BANK = 1
_COL_HW = 2
_COL_SLOPE = 3
_COL_Y = 4
_COL_X = 5
_COL_C2Y = 6
_COL_C2X = 7
_COL_TIGHT = 8


@dataclass
class _NearestSeaCache:
    """Lazy cache of the 4 m distance-to-sea transform across rivers."""
    data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def get(self, ocean: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.data is None:
            self.data = _nearest_sea(ocean)
        return self.data


def fp_profile(s: np.ndarray, L_w: float, P: Mapping[str, Any], z0: float | None = None) -> np.ndarray:
    """Graded floodplain height (m) at distance *s* (m) from the mouth.

    Over the wet reach it rises ``fp_grad`` m/m plus a concave-up ``fp_rise`` m
    so banks grow higher upstream (an entrenched upper course stands in for a
    climbing river under TF3's flat water plane). Beyond the wet reach it keeps
    rising at its gradient there (at least ``3 * fp_grad``).
    """
    z0 = P["fp_mouth"] if z0 is None else z0
    e = P.get("fp_rise_exp", 2.0)
    q = P.get("fp_rise", 9.0)
    L_eff = max(float(L_w), 1e-9)
    sw = np.clip(s, 0.0, L_eff)
    g_head = P["fp_grad"] + e * q / L_eff
    return (
        z0
        + P["fp_grad"] * sw
        + q * (sw / L_eff) ** e
        + max(3 * P["fp_grad"], g_head) * np.maximum(s - L_eff, 0.0)
    )


def finish_river(r: Mapping[str, Any], P: Mapping[str, Any], z_mouth: float | None = None) -> dict[str, Any]:
    """(Re)compute a river's wet reach, pinned reach and graded floodplain profile."""
    s = r["s"]
    z0 = P["delta_z_front"] if z_mouth is None else z_mouth
    L_w = min(P["river_wet_frac"] * s[-1], P["river_wet_max"])
    L_pin = min(L_w + P["river_pin_extra"], s[-1])
    return dict(r, L_w=L_w, L_pin=L_pin, z_fp=fp_profile(s, L_w, P, z0))


def floodplain_half_width(A: np.ndarray, P: Mapping[str, Any]) -> np.ndarray:
    """Floodplain half-width (m) as a function of drainage area *A* (m^2)."""
    return np.clip(P["fp_w"] * np.sqrt(A / 1e6), P["fp_w_min"], P["fp_w_max"])


def _cut_loops(
    ys: np.ndarray,
    xs: np.ndarray,
    dx: float,
    r_m: float,
    ratio: float,
    ok: Any = None,
) -> np.ndarray:
    """Indices of a path with loops/detours cut off (oxbow cutoff)."""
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


def _densify(ys: np.ndarray, xs: np.ndarray, *vals: np.ndarray) -> tuple[np.ndarray, ...]:
    """Fill straight gaps a cutoff left in a cell path so it is 8-connected again."""
    oy, ox, ov = [ys[:1]], [xs[:1]], [[v[:1]] for v in vals]
    for k in range(1, len(ys)):
        n = int(max(abs(ys[k] - ys[k - 1]), abs(xs[k] - xs[k - 1])))
        f = np.arange(1, n + 1) / max(n, 1)
        oy.append(np.round(ys[k - 1] + (ys[k] - ys[k - 1]) * f).astype(ys.dtype))
        ox.append(np.round(xs[k - 1] + (xs[k] - xs[k - 1]) * f).astype(xs.dtype))
        for o, v in zip(ov, vals):
            o.append(v[k - 1] + (v[k] - v[k - 1]) * f)
    return (np.concatenate(oy), np.concatenate(ox)) + tuple(np.concatenate(o) for o in ov)


def select_rivers(
    h: np.ndarray,
    ocean: np.ndarray,
    A: np.ndarray,
    rcv: np.ndarray,
    dxc: float,
    P: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Select the largest rivers reaching the sea (mouths at least ``river_sep``
    apart), traced up their main stems with loop/detour cutoffs and graded
    floodplain profiles."""
    nc = h.shape[0]
    Af = A.ravel()
    ocf = ocean.ravel()
    outlets = np.where(~ocf & ocf[rcv])[0]
    outlets = outlets[np.argsort(-Af[outlets])]
    donor = main_donor(rcv, Af)
    rivers: list[dict[str, Any]] = []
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
        path_arr = np.array(path)
        ys, xs = np.divmod(path_arr, nc)
        keep = _cut_loops(ys, xs, dxc, P.get("river_loop_r", 160.0), P.get("river_loop_ratio", 2.5))
        ys, xs, Ap = ys[keep], xs[keep], Af[path_arr[keep]]

        def flat(i: int, j: int) -> bool:
            n = int(max(abs(ys[j] - ys[i]), abs(xs[j] - xs[i]))) + 1
            ly = np.round(np.linspace(ys[i], ys[j], n)).astype(int)
            lx = np.round(np.linspace(xs[i], xs[j], n)).astype(int)
            return bool(
                not ocean[ly, lx].any()
                and h[ly, lx].max() <= max(h[ys[i], xs[i]], h[ys[j], xs[j]]) + P.get("river_detour_dh", 3.0)
            )

        keep = _cut_loops(ys, xs, dxc, P.get("river_detour_r", 1000.0), P.get("river_detour_ratio", 2.2), flat)
        ys, xs, Ap = _densify(ys[keep], xs[keep], Ap[keep].astype(np.float64))
        path_arr = ys * nc + xs
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ys), np.diff(xs)) * dxc)])
        if s[-1] < P["river_min_len"]:
            continue
        rivers.append(
            finish_river(
                {"ys": ys, "xs": xs, "s": s, "A": Ap, "h_nat": h.ravel()[path_arr].copy()},
                P,
                z_mouth=P["fp_mouth"],
            )
        )
    return rivers


def river_corridors(
    shape: tuple[int, int],
    ocean: np.ndarray,
    rivers: Sequence[Mapping[str, Any]],
    dxc: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Pinned floodplain corridors around lower courses held at graded profiles."""
    on_path = np.zeros(shape, bool)
    zmap = np.zeros(shape)
    wmap = np.zeros(shape)
    for r in rivers:
        k = r["s"] <= r["L_pin"]
        on_path[r["ys"][k], r["xs"][k]] = True
        zmap[r["ys"][k], r["xs"][k]] = r["z_fp"][k]
        wmap[r["ys"][k], r["xs"][k]] = floodplain_half_width(r["A"][k], P)
    if not on_path.any():
        return np.zeros(shape, bool), np.zeros(shape)
    d, (iy, ix) = ndimage.distance_transform_edt(~on_path, return_indices=True)
    pinned = (d * dxc <= wmap[iy, ix]) & ~ocean
    return pinned, zmap[iy, ix]


def _cross_section(
    s: np.ndarray,
    width: np.ndarray,
    L_w: float,
    P: Mapping[str, Any],
    d0: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Channel cross-section along a centreline: ``(bed, bank, hw, S, reach)``."""
    d0 = P.get("river_depth", 8.0) if d0 is None else d0
    d1 = min(P.get("river_depth_head", 3.0), d0)
    tp = P.get("river_head_taper", 300.0)
    depth = d1 + (d0 - d1) * (1.0 - np.clip(s / L_w, 0.0, 1.0))
    bank = fp_profile(s, L_w, P)
    s_we = L_w + 0.25 * tp                                     # the water ends here
    wet = smoothstep(s_we, L_w - 0.75 * tp, s)
    bed = 0.6 - (depth + 0.6) * wet
    u = np.clip((s - s_we) / HEAD_RUN, 0.0, 1.0)
    bed = np.where(s > s_we, bed + (bank - bed) * smoothstep(0.0, 1.0, u), bed)
    lo, hi = P["river_bank_slope_lo"], P["river_bank_slope_hi"]
    S = lo + (hi - lo) * smoothstep(0.1 * L_w, 0.9 * L_w, s)
    hw = 0.5 * width * (0.05 + 0.95 * smoothstep(s_we, s_we - P.get("river_head_point", 300.0), s))
    reach = hw + 2.0 * np.maximum(bank - np.maximum(bed, 0.0), 0.0) / S
    return bed, bank, hw, S, reach


def _bank_profile(X: Any, d: Any, bed: Any, bank: Any, hw: Any, S: Any, core_frac: float) -> Any:
    """Height at distance *d* (m) from the centreline on backend *X*."""
    z_w = X.maximum(bed, 0.0)
    rise = X.maximum(bank - z_w, 0.0)
    ra = X.maximum(2.0 * rise / S, PX_FINE)
    core = X.maximum(hw - BED_P * (z_w - bed) / S, core_frac * hw)
    t = X.clip((d - core) / X.maximum(hw - core, 1e-3), 0.0, 1.0)
    under = bed + (z_w - bed) * t ** BED_P
    u = X.clip((d - hw) / ra, 0.0, 1.0)
    above = z_w + rise * (1.0 - (1.0 - u) ** 2) + S * X.maximum(d - hw - ra, 0.0)
    return X.where(d <= hw, under, above)


def _smooth_min(a: np.ndarray, win: int) -> np.ndarray:
    """Smooth lower envelope of *a* over windows of *win* samples."""
    return ndimage.gaussian_filter1d(ndimage.minimum_filter1d(a, win, mode="nearest"), win / 4.0, mode="nearest")


def _sine_generated(
    ua: np.ndarray,
    lam: np.ndarray,
    rng: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sine-generated meander train (Langbein & Leopold 1966) with mild Kinoshita skew."""
    om0 = P.get("meander_omega", 0.85)
    om_max = P.get("meander_omega_max", 1.15)
    M = 64
    V = ua[-1]
    nb = int(V / (0.25 * lam.min())) + 8

    def corr(sd_bends: float) -> np.ndarray:
        z = ndimage.gaussian_filter1d(rng.standard_normal(nb), sd_bends)
        return z / (z.std() + 1e-12)

    bc = np.arange(nb) + 0.5
    c = np.arange(nb * M + 1) / M
    straight = 0.05 + 0.95 * smoothstep(-1.3, -0.3, corr(2.5))
    z = 0.9 * rng.standard_normal(nb) + 0.45 * corr(2.0)
    om = np.clip(om0 * np.interp(c, bc, np.exp(P.get("meander_omega_sd", 0.3) * z) * straight), 0.0, om_max)
    lm = np.interp(c, bc, rng.uniform(8.0, 16.0, nb) / 12.0)
    js = np.interp(c, bc, rng.uniform(-1.0, 1.0, nb) / 16.0)
    jf = rng.uniform(0.0, 1.0) / 64.0
    phi = rng.uniform(0.0, 2 * np.pi) + np.pi * c
    th = om * np.sin(phi) + om ** 3 * (js * np.cos(3 * phi) - jf * np.sin(3 * phi))
    cs, sn = np.cos(th), np.sin(th)
    arc = lm / (2 * M * special.j0(om))
    u = np.zeros(c.size)
    for _ in range(4):
        ds = arc * np.interp(u, ua, lam)
        u = np.concatenate([[0.0], np.cumsum(0.5 * (cs[1:] + cs[:-1]) * ds[:-1])])
    w = np.concatenate([[0.0], np.cumsum(0.5 * (sn[1:] + sn[:-1]) * ds[:-1])])
    ap = np.nonzero(np.sign(th[1:]) != np.sign(th[:-1]))[0]
    if ap.size < 2:
        return u, w * 0.0, np.array([0.0, u[-1]]), np.ones(2)
    ug = np.arange(0.0, u[-1], PX_FINE)
    mid = np.interp(ug, 0.5 * (u[ap[1:]] + u[ap[:-1]]), 0.5 * (w[ap[1:]] + w[ap[:-1]]))
    w = w - np.interp(u, ug, ndimage.gaussian_filter1d(mid, 0.3 * np.median(lam) / PX_FINE, mode="nearest"))
    end = min(np.searchsorted(u, V) + 1, u.size)
    return u[:end], w[:end], u[ap], np.abs(w[ap])


def _base_width(A: np.ndarray, P: Mapping[str, Any]) -> np.ndarray:
    return np.maximum(P["river_w_min"], P["river_w_coef"] * np.sqrt(A / 1e6))


def _smooth_valley_axis(
    r: Mapping[str, Any],
    s_end: float,
    L_w: float,
    L_b: float,
    lam_k: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample the coarse river path to 1 px and build a width-adaptive smooth valley axis."""
    k = r["s"] <= s_end
    sig = min(
        max(P["river_smooth"], P.get("meander_axis_smooth", 0.25) * lam_k * float(np.median(_base_width(r["A"][k], P)))),
        P.get("river_smooth_max", 100.0),
    )
    sig_est = max(sig, P.get("estuary_axis_max", 250.0))
    pad = 3.0 * sig_est
    k = r["s"] <= s_end + pad
    ys = r["ys"][k] * float(UPSAMPLE)
    xs = r["xs"][k] * float(UPSAMPLE)
    s0 = r["s"][k]
    A = r["A"][k]
    wf = np.asarray(r["w_fp"], float)[k] if "w_fp" in r else floodplain_half_width(A, P)
    if len(ys) > 3:
        dy, dx = ys[0] - ys[3], xs[0] - xs[3]
        ln = math.hypot(dy, dx) + 1e-9
        ext = np.arange((SEA_RUN + pad) / PX_FINE, 0, -2.0)
        ys = np.concatenate([ys[0] + dy / ln * ext, ys])
        xs = np.concatenate([xs[0] + dx / ln * ext, xs])
        s0 = np.concatenate([-ext * PX_FINE, s0])
        A = np.concatenate([np.full(ext.size, A[0]), A])
        wf = np.concatenate([np.full(ext.size, wf[0]), wf])
    st = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ys), np.diff(xs)))])
    t = np.arange(0.0, st[-1], 1.0)
    py, px = np.interp(t, st, ys), np.interp(t, st, xs)
    s = np.interp(t, st, s0)
    A = np.interp(t, st, A)
    wb_p = _base_width(A, P)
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
            ay += wj * ndimage.gaussian_filter1d(py, sj / PX_FINE, mode="nearest")
            ax += wj * ndimage.gaussian_filter1d(px, sj / PX_FINE, mode="nearest")
    w_fp = np.interp(t, st, wf)
    k = (s >= -SEA_RUN) & (s <= s_end)
    dev = cKDTree(np.column_stack([py, px])).query(np.column_stack([ay[k], ax[k]]))[0] * PX_FINE
    return ay[k], ax[k], s[k], A[k], w_fp[k], dev


def river_centerline(
    r: Mapping[str, Any],
    rng: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fine-grid centreline of a river's wet reach with width variation, mild
    wandering, and corridor-confined sine-generated meanders."""
    L_w = r["L_w"]
    L_e = P["estuary_len"]
    s_end = L_w + 0.25 * P.get("river_head_taper", 300.0) + HEAD_RUN
    lam_k = P.get("meander_lambda", 12.0)
    L_b = max(L_e, P.get("estuary_frac", 0.3) * L_w)

    ay, ax, s, A, w_fp, dev = _smooth_valley_axis(r, s_end, L_w, L_b, lam_k, P)
    ua = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ay), np.diff(ax)))]) * PX_FINE
    ty, tx = np.gradient(ay), np.gradient(ax)
    tl = np.hypot(ty, tx) + 1e-12
    ny, nx = tx / tl, -ty / tl
    kap = np.gradient(np.unwrap(np.arctan2(ty, tx)), ua)
    wb = _base_width(A, P)

    # Channel width: regime width tapering at head + exponential estuary funnel + noise.
    wb0 = float(wb[np.argmin(np.abs(s))])
    hf = P.get("river_head_w", 0.5)
    head = hf + (1.0 - hf) * smoothstep(L_w, (1.0 - P.get("river_head_frac", 0.25)) * L_w, s)
    wrng = np.random.default_rng(int(r["s"][-1]) + 7919)        # own stream: meanders stay unchanged
    xw = np.concatenate([[0.0], np.cumsum(np.diff(ua) / wb[1:])])
    gw = np.arange(0.0, xw[-1] + 1.0, 0.25)
    nzw = ndimage.gaussian_filter1d(wrng.standard_normal(gw.size), 6.0 / 0.25)
    irr = 1.0 + P.get("river_w_noise", 0.1) * np.interp(xw, gw, nzw / (nzw.std() + 1e-12))
    est = P.get("estuary_k", 1.5) * wb0 * np.exp(-np.maximum(s, 0) / L_b)
    wch = wb * head + est
    width = wch * np.clip(irr, 0.7, 1.3)
    lam = lam_k * wch

    # Room for wandering and free meanders inside the floodplain corridor.
    reach = _cross_section(s, width, L_w, P)[4]
    edge = np.maximum(0.5 * width + P.get("meander_margin", 15.0), np.minimum(reach, 0.5 * width + 60.0))
    room = np.clip(np.minimum(w_fp - edge - dev, 0.7 / (np.abs(kap) + 1e-9)), 0.0, None)
    fade = (
        smoothstep(0.25 * L_e, 1.25 * L_e, s)
        * smoothstep(2.4, 1.6, wch / (wb * head))
        * smoothstep(L_w + 200.0, L_w - max(600.0, 2.0 * lam[-1]), s)
    )
    du = ua[-1] / (ua.size - 1)
    win = max(3, int(np.median(lam) / du))
    env = np.minimum(_smooth_min(room, win), room) * fade

    g = np.arange(0.0, xw[-1] + 1.0, 0.25)
    nz = ndimage.gaussian_filter1d(rng.standard_normal(g.size), P.get("wander_len", 3.5) / 0.25)
    a_w = np.minimum(P.get("wander_amp", 1.0) * wb, 0.4 * env)
    wander = np.interp(xw, g, nz / (nz.std() + 1e-12)) * a_w

    conf = smoothstep(P.get("meander_conf_lo", 3.5), P.get("meander_conf_hi", 7.0), env / wch)
    env_m = np.maximum(env - 2.5 * a_w, 0.0) * conf
    env_m *= smoothstep(0.75, 1.5, env_m / wch)

    u, w, u_ap, a_ap = _sine_generated(ua, lam, rng, P)
    f = np.minimum(1.0, env_m / (np.interp(ua, u_ap, a_ap) + 1e-6))
    f = _smooth_min(f, max(3, win // 2))
    w = w * np.interp(u, ua, f) + np.interp(u, ua, wander)
    w = np.clip(w, -np.interp(u, ua, room), np.interp(u, ua, room))

    my, mx = np.interp(u, ua, ny), np.interp(u, ua, nx)
    ml = np.hypot(my, mx) + 1e-12
    y = np.interp(u, ua, ay) + w / PX_FINE * my / ml
    x = np.interp(u, ua, ax) + w / PX_FINE * mx / ml
    st = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(y), np.diff(x)))])
    k = np.concatenate([[True], np.diff(st) > 1e-9])
    y, x, u, st = y[k], x[k], u[k], st[k]
    t = np.arange(0.0, st[-1], 1.0)
    uu = np.interp(t, st, u)
    return (
        np.interp(t, st, y),
        np.interp(t, st, x),
        np.interp(uu, ua, s),
        np.interp(uu, ua, width),
        np.interp(uu, ua, w_fp),
    )


def _reach_sea(
    y: np.ndarray,
    x: np.ndarray,
    s: np.ndarray,
    width: np.ndarray,
    L_w: float,
    ocean: np.ndarray,
    sea_cache: _NearestSeaCache,
    P: Mapping[str, Any],
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Ensure a river's wet channel touches *ocean* and breaks through narrow coastal strips."""
    n = ocean.shape[0]

    def wet_in_sea(yy: np.ndarray, xx: np.ndarray, ss: np.ndarray, ww: np.ndarray):
        iy = np.clip(np.round(yy).astype(int), 0, n - 1)
        ix = np.clip(np.round(xx).astype(int), 0, n - 1)
        wet = _cross_section(ss, ww, L_w, P)[0] < 0
        return iy, ix, wet, ocean[iy, ix] & wet

    iy, ix, wet, hit = wet_in_sea(y, x, s, width)
    if not wet.any():
        return y, x, s, width, float(s[0])
    d, oy, ox = sea_cache.get(ocean)
    gy, gx = -np.gradient(ndimage.gaussian_filter1d(y, 4.0)), -np.gradient(ndimage.gaussian_filter1d(x, 4.0))
    s_brk = min(0.35 * L_w, P.get("river_break_s", 2500.0))
    ds = d[iy, ix] * PX_FINE
    if hit.any():
        c = np.nonzero(hit & (s <= s_brk))[0]
        jc = int((c if c.size else np.nonzero(hit)[0]).max())
        j: int | None = None
    else:
        ey, ex = oy[iy, ix] - y, ox[iy, ix] - x
        cos_a = (gy * ey + gx * ex) / (np.hypot(gy, gx) * np.hypot(ey, ex) + 1e-12)
        cost = np.where(wet, ds * (2.0 - cos_a) + 0.25 * np.abs(s), np.inf)
        j = jc = int(np.argmin(cost))
    idx = np.arange(len(s))
    brk = (
        wet
        & (idx > jc)
        & (s <= s_brk)
        & (ds - 0.5 * width < P.get("river_break_gap", 200.0))
        & ((idx - jc) * PX_FINE > 2.0 * ds + 150.0)
    )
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
        m0 = L * max(0.5, float(t0 @ e1))
        tt = np.linspace(0.0, 1.0, int(4 * L) + 8)[:, None]
        seg = (
            (2 * tt ** 3 - 3 * tt ** 2 + 1) * p0
            + (tt ** 3 - 2 * tt ** 2 + tt) * m0 * t0
            + (3 * tt ** 2 - 2 * tt ** 3) * p1
            + (tt ** 3 - tt ** 2) * L * e1
        )
        sl = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))])
        tq = np.append(np.arange(1.0, sl[-1], 1.0), sl[-1])[::-1]
        y = np.concatenate([np.interp(tq, sl, seg[:, 0]), y[j:]])
        x = np.concatenate([np.interp(tq, sl, seg[:, 1]), x[j:]])
        s = np.concatenate([s[j] - tq * PX_FINE, s[j:]])
        width = np.concatenate([np.full(tq.size, width[j]), width[j:]])
        log(f"  {name}: channel joined to the sea by a {sl[-1] * PX_FINE:.0f} m reach")
        iy, ix, wet, hit = wet_in_sea(y, x, s, width)
    c = np.nonzero(hit & (s <= s_brk))[0]
    if c.size == 0:
        c = np.nonzero(hit)[0]
    j_cut = int(c.max()) if c.size else 0
    return y[j_cut:], x[j_cut:], s[j_cut:], width[j_cut:], float(s[j_cut])


@xp.stage
def _nearest_sea(ocean: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance (px) to the nearest sea pixel and its row and column."""
    d, ind = xp.edt(~xp.dev(ocean), return_indices=True)
    return xp.host(d), xp.host(ind[0]), xp.host(ind[1])


def _estuary(
    y: np.ndarray,
    x: np.ndarray,
    s: np.ndarray,
    width: np.ndarray,
    ocean: np.ndarray,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extend a river mouth along a narrow ria arm to broad water."""
    n = ocean.shape[0]
    w = float(width[0])
    cy, cx = int(round(y[0])), int(round(x[0]))
    R = int(P.get("estuary_reach", 2000.0) / PX_FINE)
    y0, y1, x0, x1 = max(0, cy - R), min(n, cy + R + 1), max(0, cx - R), min(n, cx + R + 1)
    oc = ocean[y0:y1, x0:x1]
    if not oc.any():
        return y, x, s, width
    dl = ndimage.distance_transform_edt(oc) * PX_FINE
    broad = oc & (dl >= max(0.6 * w, 40.0))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    near = np.hypot(yy - cy, xx - cx) * PX_FINE < 1.5 * w
    if (broad & near).any():
        return y, x, s, width
    _, (iy, ix) = ndimage.distance_transform_edt(~oc, return_indices=True)
    sy, sx = iy[cy - y0, cx - x0], ix[cy - y0, cx - x0]
    g = sea_geodesic(
        oc,
        4.0 * np.exp(-dl / 30.0),
        np.array([sy * oc.shape[1] + sx], np.int64),
        PX_FINE,
        1.0,
    )
    gb = np.where(broad, g, np.inf)
    k = int(np.argmin(gb))
    if not np.isfinite(gb.flat[k]):
        return y, x, s, width
    py, px = divmod(k, oc.shape[1])
    path = np.array(trace_geodesic_path(g, py, px, max_steps=4 * R), np.float64) + [y0, x0]
    ey = np.concatenate([path[:, 0], y])
    ex = np.concatenate([path[:, 1], x])
    seg = np.hypot(np.diff(path[:, 0], append=y[0]), np.diff(path[:, 1], append=x[0]))
    es = np.concatenate([s[0] - np.cumsum(seg[::-1])[::-1] * PX_FINE, s])
    ew = np.concatenate([np.full(len(path), w), width])
    sig = max(2.0, 0.6 * w / PX_FINE)
    ey = ndimage.gaussian_filter1d(ey, sig, mode="nearest")
    ex = ndimage.gaussian_filter1d(ex, sig, mode="nearest")
    st = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ey), np.diff(ex)))])
    t = np.arange(0.0, st[-1], 1.0)
    log(f"  river mouth on a narrow arm: estuary continued {len(path) * PX_FINE:.0f} m to broad water")
    return np.interp(t, st, ey), np.interp(t, st, ex), np.interp(t, st, es), np.interp(t, st, ew)


def carve_rivers(
    h: np.ndarray,
    ocean: np.ndarray,
    rivers: Sequence[Mapping[str, Any]],
    rng: np.random.Generator,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Cut the wet reaches below the 0 m water plane and open funnel mouths."""
    n = h.shape[0]
    mark = np.zeros(h.shape, bool)
    idx_map = np.full(h.shape, -1, np.int32)
    attr: list[np.ndarray] = []
    rid: list[np.ndarray] = []
    mouths: list[tuple[int, int, float]] = []
    sea_cache = _NearestSeaCache()
    base = 0
    for i, r in enumerate(rivers):
        y, x, s, width, _ = river_centerline(r, rng, P)
        y, x, s, width, s_c = _reach_sea(y, x, s, width, r["L_w"], ocean, sea_cache, P, f"river {i}")
        y, x, s, width = _estuary(y, x, s, width, ocean, P)
        cy = int(np.clip(round(y[0]), 0, n - 1))
        cx = int(np.clip(round(x[0]), 0, n - 1))
        rb = int(1000.0 / PX_FINE)
        bay = h[max(0, cy - rb):cy + rb + 1, max(0, cx - rb):cx + rb + 1]
        bayoc = ocean[max(0, cy - rb):cy + rb + 1, max(0, cx - rb):cx + rb + 1]
        bay_depth = float(np.median(-bay[bayoc])) if bayoc.any() else P["river_depth"]
        bed, bank, hw, S, _ = _cross_section(
            s,
            width,
            r["L_w"],
            P,
            d0=float(np.clip(bay_depth, 1.0, P["river_depth"])),
        )
        rr = int(60.0 / PX_FINE)
        win = h[max(0, cy - rr):cy + rr + 1, max(0, cx - rr):cx + rr + 1]
        winoc = ocean[max(0, cy - rr):cy + rr + 1, max(0, cx - rr):cx + rr + 1]
        sea_bed = float(np.median(win[winoc])) if winoc.any() else -P["shelf_z0"]
        t = smoothstep(s_c, s_c + P.get("river_mouth_fade", 400.0), s)
        bed = np.minimum(bed, 0.0) * t + min(sea_bed, -0.3) * (1.0 - t)
        sg = max(6.0, 1.5 * float(np.median(width)) / PX_FINE)
        sy, sx = ndimage.gaussian_filter1d(y, sg, mode="nearest"), ndimage.gaussian_filter1d(x, sg, mode="nearest")
        c2y, c2x = np.gradient(np.gradient(sy)), np.gradient(np.gradient(sx))
        tight = np.clip(P.get("river_bend_k", 1.2) * width / PX_FINE * np.hypot(c2y, c2x) - 0.1, 0.0, 1.0)
        tight = ndimage.gaussian_filter1d(tight, sg, mode="nearest")
        attr.append(np.column_stack((bed, bank, hw, S, y, x, c2y, c2x, tight)))
        rid.append(np.full(len(s), i))
        mouths.append((cy, cx, min(float(width[0]), P.get("funnel_w_max", 90.0))))
        iy = np.clip(np.round(y).astype(int), 0, n - 1)
        ix = np.clip(np.round(x).astype(int), 0, n - 1)
        idx_map[iy, ix] = base + np.arange(len(s))
        mark[iy, ix] = True
        base += len(s)
    del sea_cache
    if not attr:
        return h
    return _carve(h, ocean, mark, idx_map, np.concatenate(attr), np.concatenate(rid), mouths, P)


@xp.stage
def _carve(
    h: np.ndarray,
    ocean: np.ndarray,
    mark: np.ndarray,
    idx_map: np.ndarray,
    attr: np.ndarray,
    rid: np.ndarray,
    mouths: Sequence[tuple[int, int, float]],
    P: Mapping[str, Any],
) -> np.ndarray:
    """Carve channel cross-sections around marked centreline pixels, open funnel
    mouths, and warn if any carved water fails to connect to the sea."""
    X = xp.np
    n = h.shape[0]
    h_d = xp.dev(h)
    ocean_d = xp.dev(ocean)
    attr_d = xp.dev(attr)
    d, (jy, jx) = xp.edt(~xp.dev(mark), return_indices=True)
    k = xp.dev(idx_map)[jy, jx]
    del jy, jx
    d *= PX_FINE
    asym = P.get("river_bend_asym", 0.7)
    bed = attr_d[:, _COL_BED]
    bank = attr_d[:, _COL_BANK]
    hw = attr_d[:, _COL_HW]
    S = attr_d[:, _COL_SLOPE]
    reach = hw + 2.0 * X.maximum(bank - X.maximum(bed, 0.0), 0.0) / S * float(np.exp(asym)) + BANK_EXT
    near = d < reach[k] + PX_FINE
    kn = k[near]
    del k
    a = attr_d[kn]
    py, px = X.nonzero(near)
    inside = (py - a[:, _COL_Y]) * a[:, _COL_C2Y] + (px - a[:, _COL_X]) * a[:, _COL_C2X] > 0
    S_px = a[:, _COL_SLOPE] * X.exp(asym * a[:, _COL_TIGHT] * X.where(inside, -1.0, 1.0))
    prof = _bank_profile(
        X, d[near], a[:, _COL_BED], a[:, _COL_BANK], a[:, _COL_HW], S_px, P.get("river_core_frac", 0.3)
    )
    del d, a, py, px, inside, S_px
    hn = h_d[near]
    out = h_d.copy()
    out[near] = X.minimum(hn, prof)

    for cy, cx, w in mouths:
        rr = int((1.5 * w + 120.0) / PX_FINE)
        y0, y1, x0, x1 = max(0, cy - rr), min(n, cy + rr + 1), max(0, cx - rr), min(n, cx + rr + 1)
        win = xp.host(out[y0:y1, x0:x1]).copy()
        wet = win < 0
        rad = max(2, int(0.5 * w / PX_FINE))
        disk = np.hypot(*np.mgrid[-rad:rad + 1, -rad:rad + 1]) <= rad
        closed = ndimage.binary_closing(np.pad(wet, rad), structure=disk)[rad:-rad, rad:-rad]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        add = closed & ~wet & (np.hypot(yy - cy, xx - cx) <= rr)
        enclosed = ndimage.binary_fill_holes(wet | add) & ~(wet | add)
        lab, nl = ndimage.label(enclosed)
        if nl:
            sizes = np.bincount(lab.ravel(), minlength=nl + 1)[1:]
            add |= np.isin(lab, np.where(sizes < 6 * disk.sum())[0] + 1)
        if add.any():
            num = ndimage.gaussian_filter(np.where(wet, win, 0.0), rad)
            den = ndimage.gaussian_filter(wet.astype(np.float64), rad)
            fill = np.minimum(num / np.maximum(den, 1e-6), -0.3)
            win[add] = np.minimum(win[add], fill[add])
            out[y0:y1, x0:x1] = xp.dev(win)

    lab, nl = xp.label((out < 0) | ocean_d)
    to_sea = X.bincount(lab[ocean_d], minlength=nl + 1) > 0
    to_sea[0] = False
    carved = (prof < hn) & (prof < 0) & ~ocean_d[near]
    cut = carved & ~to_sea[lab[near]]
    rk = xp.dev(rid)[kn]
    for i in range(len(mouths)):
        m = rk == i
        if (cut & m).any():
            log(f"  WARNING: river {i}: {int((cut & m).sum()) * PX_FINE ** 2 / 1e6:.3f} of "
                f"{int((carved & m).sum()) * PX_FINE ** 2 / 1e6:.3f} km^2 of carved water not connected to the sea")
    return xp.host(out)
