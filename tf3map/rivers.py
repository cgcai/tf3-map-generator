"""Major rivers: selection, graded corridors, centrelines and carving
below the 0 m water plane."""
import math

import numpy as np
from scipy import ndimage

from .common import PX_FINE, UPSAMPLE
from .kernels import main_donor
from .noise import smoothstep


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

def river_centerline(r, rng, P):
    """Fine-grid centreline of a river's wet reach: the coarse D8 path,
    resampled, smoothed and given meanders that stay inside the
    floodplain corridor. Returns y, x (fine px), s (m), water width (m),
    corridor half-width (m)."""
    k = r["s"] <= r["L_w"] + 400.0
    ys = r["ys"][k] * UPSAMPLE
    xs = r["xs"][k] * UPSAMPLE
    s0 = r["s"][k]
    A = r["A"][k]
    # extend 300 m out to sea along the initial direction
    if len(ys) > 3:
        dy, dx = ys[0] - ys[3], xs[0] - xs[3]
        ln = math.hypot(dy, dx) + 1e-9
        ext = np.arange(300.0 / PX_FINE, 0, -2.0)
        ys = np.concatenate([ys[0] + dy / ln * ext, ys])
        xs = np.concatenate([xs[0] + dx / ln * ext, xs])
        s0 = np.concatenate([-ext * PX_FINE, s0])
        A = np.concatenate([np.full(ext.size, A[0]), A])
    # uniform resampling at 1 px, then smoothing
    st = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ys), np.diff(xs)))])
    t = np.arange(0.0, st[-1], 1.0)
    y = ndimage.gaussian_filter1d(np.interp(t, st, ys), P["river_smooth"] / PX_FINE, mode='nearest')
    x = ndimage.gaussian_filter1d(np.interp(t, st, xs), P["river_smooth"] / PX_FINE, mode='nearest')
    s = np.interp(t, st, s0)
    A = np.interp(t, st, A)
    width = np.maximum(P["river_w_min"], P["river_w_coef"] * np.sqrt(A / 1e6)) \
        + P["estuary_w"] * np.exp(-np.maximum(s, 0) / P["estuary_len"])
    w_fp = np.clip(P["fp_w"] * np.sqrt(A / 1e6), P["fp_w_min"], P["fp_w_max"])
    # meanders: wavelength ~11 channel widths, amplitude limited by the
    # room left in the floodplain, faded out in the estuary
    lam = 11.0 * width
    phase = 2 * math.pi * np.cumsum(PX_FINE / lam) + rng.uniform(0, 2 * math.pi)
    phase += 1.2 * ndimage.gaussian_filter1d(rng.standard_normal(t.size), 400.0 / PX_FINE) * 20.0
    amp = np.clip(w_fp - 0.5 * width - 15.0, 0.0, None) * 0.8 * smoothstep(300.0, 1500.0, s)
    amp = np.minimum(amp, 0.35 * lam)
    ty = np.gradient(y)
    tx = np.gradient(x)
    tl = np.hypot(ty, tx) + 1e-9
    off = amp / PX_FINE * np.sin(phase)
    y = y + off * (tx / tl)
    x = x - off * (ty / tl)
    return y, x, s, width, w_fp

def carve_rivers(h, ocean, rivers, rng, P):
    """Cut the wet reaches below the 0 m water plane: a U-shaped channel,
    depth fading to 0 at the head of the wet reach, banks rising to the
    floodplain level."""
    n = h.shape[0]
    mark = np.zeros(h.shape, bool)
    attr = []          # per sample: s, width, depth, bank level
    idx_map = np.full(h.shape, -1, np.int32)
    for r in rivers:
        y, x, s, width, _ = river_centerline(r, rng, P)
        L_w = r["L_w"]
        frac = np.clip(s / L_w, 0.0, 1.0)
        depth = P["river_depth"] * np.sqrt(1.0 - frac) + 0.6 * (1.0 - frac)
        bank = P["fp_mouth"] + P["fp_grad"] * np.clip(s, 0, None)
        iy = np.clip(np.round(y).astype(int), 0, n - 1)
        ix = np.clip(np.round(x).astype(int), 0, n - 1)
        base = len(attr)
        for j in range(len(s)):
            attr.append((width[j], depth[j], bank[j]))
        idx_map[iy, ix] = base + np.arange(len(s))
        mark[iy, ix] = True
    if not attr:
        return h, 0
    attr = np.array(attr)
    d, (jy, jx) = ndimage.distance_transform_edt(~mark, return_indices=True)
    d *= PX_FINE
    k = idx_map[jy, jx]
    w = attr[k, 0]
    bed = -attr[k, 1]
    bank = attr[k, 2]
    core = 0.5 * w - 0.25 * w      # flat bed out to a quarter width from the centre
    outer = 0.5 * w + P["river_bank_w"]
    u = np.clip((d - core) / (outer - core), 0.0, 1.0)
    prof = bed + (bank - bed) * u * u * (3.0 - 2.0 * u)
    near = d < outer + 1.0
    out = h.copy()
    out[near] = np.minimum(h[near], prof[near])
    n_wet = int(((out < 0) & ~ocean).sum())
    return out, n_wet

def fill_isolated_water(h, ocean):
    water = h < 0
    lab, n = ndimage.label(water, structure=np.ones((3, 3)))
    if n == 0:
        return h
    touches = np.zeros(n + 1, bool)
    touches[np.unique(lab[ocean & water])] = True
    touches[0] = False
    iso = water & ~touches[lab]
    h = h.copy()
    h[iso] = 0.3
    return h
