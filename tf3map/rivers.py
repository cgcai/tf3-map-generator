"""Major rivers: selection, graded corridors, centrelines and carving
below the 0 m water plane."""
import math

import numpy as np
from scipy import ndimage, special
from scipy.spatial import cKDTree

from . import xp
from .common import PX_FINE, UPSAMPLE, log
from .coast import sea_geodesic
from .kernels import main_donor
from .noise import smoothstep

SEA_RUN = 300.0     # the centreline starts this far (m) out to sea from the coarse mouth ...
HEAD_RUN = 400.0    # ... and ends this far past the head of the wet reach


def _cut_loops(ys, xs, dx, r_m, ratio):
    """Indices of a path with its loops cut off: wherever the path returns
    within r_m of an earlier point after travelling more than `ratio` times
    the straight distance, it takes the shortcut (an oxbow cutoff). D8 paths
    over near-flat valley floors wander and hook; true meanders are added
    later where the floodplain is wide."""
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
            nb = nb[s[nb] - s[i] > ratio * np.maximum(d, 1.0)]
        i = int(nb.max()) if nb.size else i + 1
    return np.array(keep)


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
        path, ys, xs = path[keep], ys[keep], xs[keep]
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ys), np.diff(xs)) * dxc)])
        if s[-1] < P["river_min_len"]:
            continue
        # Graded floodplain: rises fp_grad m/m from fp_mouth over the wet
        # reach (where the bed is cut below the 0 m water plane), then three
        # times steeper over a short pinned reach upstream of it.
        L_w = min(P["river_wet_frac"] * s[-1], P["river_wet_max"])
        L_pin = min(L_w + P["river_pin_extra"], s[-1])
        z_fp = P["fp_mouth"] + P["fp_grad"] * np.minimum(s, L_w) + 3 * P["fp_grad"] * np.maximum(s - L_w, 0)
        rivers.append({"ys": ys, "xs": xs, "s": s, "A": Af[path], "h_nat": h.ravel()[path].copy(),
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
    """Channel cross-section along a centreline: bed and bank levels (m),
    half-width of the flat core and run of the bank slope (m). The bed is
    deepest at the mouth (river_depth), shallows linearly to
    river_depth_head at the head of the wet reach, ends there over a short
    taper and then fades into the floodplain. The bank is a smoothstep from
    the core edge to the floodplain, never steeper than river_bank_slope,
    placed so that the waterline sits at half the water width."""
    d0 = P.get("river_depth", 5.0) if d0 is None else d0
    d1 = min(P.get("river_depth_head", 1.5), d0)
    tp = P.get("river_head_taper", 300.0)
    depth = d1 + (d0 - d1) * (1.0 - np.clip(s / L_w, 0.0, 1.0))
    bank = P["fp_mouth"] + P["fp_grad"] * np.clip(s, 0.0, None)
    wet = smoothstep(L_w + 0.25 * tp, L_w - 0.75 * tp, s)
    bed = 0.6 - (depth + 0.6) * wet
    bed = bed + (bank - 0.3 - bed) * smoothstep(L_w + 0.25 * tp, max(L_w + HEAD_RUN, L_w + 0.25 * tp + 50.0), s)
    rise = bank - bed
    run = np.maximum(P["river_bank_w"] + 0.25 * width, 1.5 * rise / P.get("river_bank_slope", 1.0 / 3.0))
    q = np.clip(-bed / rise, 0.0, 1.0)                     # waterline, as a fraction of the rise
    u0 = 0.5 - np.sin(np.arcsin(1.0 - 2.0 * q) / 3.0)      # ... and of the run (inverse smoothstep)
    core = np.maximum(0.5 * width - u0 * run, 0.0)
    return bed, bank, core, run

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
    pad = 3.0 * sig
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
    # valley axis: uniform resampling at 1 px, then smoothing
    st = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ys), np.diff(xs)))])
    t = np.arange(0.0, st[-1], 1.0)
    py, px = np.interp(t, st, ys), np.interp(t, st, xs)
    ay = ndimage.gaussian_filter1d(py, sig / PX_FINE, mode='nearest')
    ax = ndimage.gaussian_filter1d(px, sig / PX_FINE, mode='nearest')
    s = np.interp(t, st, s0)
    A = np.interp(t, st, A)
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
    width = wb + P["estuary_w"] * np.exp(-np.maximum(s, 0) / L_e)
    lam = lam_k * wb                                           # valley meander wavelength (m)

    # room for meandering: the bank top must stay inside the corridor, and
    # offsets stay well inside the radius of tight valley bends
    _, _, core, run = _cross_section(s, width, L_w, P)
    edge = np.maximum(0.5 * width + P.get("meander_margin", 15.0), core + run)
    room = np.clip(np.minimum(w_fp - edge - dev, 0.7 / (np.abs(kap) + 1e-9)), 0.0, None)
    fade = smoothstep(0.25 * L_e, 1.25 * L_e, s) * smoothstep(L_w + 200.0, L_w - max(600.0, 2.0 * lam[-1]), s)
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
    conf = smoothstep(P.get("meander_conf_lo", 3.5), P.get("meander_conf_hi", 7.0), env / wb)
    env_m = np.maximum(env - 2.5 * a_w, 0.0) * conf
    env_m *= smoothstep(0.75, 1.5, env_m / wb)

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
    if not hit.any():
        if not sea:
            sea.extend(_nearest_sea(ocean))
        d, oy, ox = sea
        # leave where the sea is close, ahead rather than behind, near the mouth
        gy, gx = -np.gradient(ndimage.gaussian_filter1d(y, 4.0)), -np.gradient(ndimage.gaussian_filter1d(x, 4.0))
        ey, ex = oy[iy, ix] - y, ox[iy, ix] - x
        cos_a = (gy * ey + gx * ex) / (np.hypot(gy, gx) * np.hypot(ey, ex) + 1e-12)
        cost = np.where(wet, d[iy, ix] * PX_FINE * (2.0 - cos_a) + 0.25 * np.abs(s), np.inf)
        j = int(np.argmin(cost))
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
        log(f"  {name}: wet channel short of the sea, joined to it by a {sl[-1] * PX_FINE:.0f} m reach")
        iy, ix, wet, hit = wet_in_sea(y, x, s, width)
    # cut back to the first contact with the sea coming down from the head
    c = np.nonzero(hit & (s <= min(0.3 * L_w, 1000.0)))[0]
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
    attr, rid = [], []          # per centreline sample: bed, bank, core, run; river index
    mouths = []                 # per river: mouth pixel (y, x) and water width there (m)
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
        bed, bank, core, run = _cross_section(s, width, r["L_w"], P,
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
        attr.append(np.column_stack((bed, bank, core, run)))
        rid.append(np.full(len(s), i))
        mouths.append((cy, cx, float(width[0])))
        iy = np.clip(np.round(y).astype(int), 0, n - 1)
        ix = np.clip(np.round(x).astype(int), 0, n - 1)
        idx_map[iy, ix] = base + np.arange(len(s))
        mark[iy, ix] = True
        base += len(s)
    del sea
    if not attr:
        return h, 0
    return _carve(h, ocean, mark, idx_map, np.concatenate(attr), np.concatenate(rid), mouths)

@xp.stage
def _carve(h, ocean, mark, idx_map, attr, rid, mouths):
    """Carve the channel cross-sections around the marked centreline pixels
    (idx_map: their sample index into attr = bed, bank, core, run; rid:
    river per sample), open the mouths and check the water is connected to
    the sea."""
    X = xp.np
    n = h.shape[0]
    h = xp.dev(h)
    ocean = xp.dev(ocean)
    attr = xp.dev(attr)
    d, (jy, jx) = xp.edt(~xp.dev(mark), return_indices=True)
    k = xp.dev(idx_map)[jy, jx]
    del jy, jx
    d *= PX_FINE
    near = d < (attr[:, 2] + attr[:, 3])[k] + PX_FINE
    kn = k[near]
    del k
    bed, bank, core, run = attr[kn].T
    prof = bed + (bank - bed) * smoothstep(core, core + run, d[near])
    del d
    hn = h[near]
    out = h.copy()
    out[near] = X.minimum(hn, prof)

    # Open each mouth into the sea like a funnel: close the gap between the
    # river's water and the sea around the mouth (instead of a rounded cap
    # touching narrow ria water at one point); the new water takes the
    # depth of the water around it.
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
