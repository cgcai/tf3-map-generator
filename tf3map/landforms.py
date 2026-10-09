"""Landforms that are added to the evolved terrain rather than evolved.

Danxia (red-bed) caprock mesas: see danxia().

Tower karst, after Guilin-Yangshuo on the Li River: limestone towers 60-250 m
high and 100-400 m across, with near-vertical lower walls and domed tops,
rise abruptly from a flat alluvial plain. Peak clusters (fengcong) share a
common base and form serrated ridges with closed hollows (cockpits) between
the peaks; isolated towers (peak forest, fenglin) stand alone on the plain,
taller and steeper-walled. Wide flat corridors follow the rivers. Ha Long
Bay is the same landscape drowned: towers rise straight out of a shallow sea
with cliffs at the waterline, in clusters separated by open channels.
"""
import math

import numpy as np
from numba import njit
from scipy import ndimage

from .noise import spectral_noise, smoothstep


def danxia(h, zone, ocean, dx, P, seed=0, trend=0.0):
    """Red-bed (Danxia) landforms in `zone`: blocky mesas (danxia_blocks = 1,
    danxia_blocks()) or the earlier caprock transfer (0, danxia_caprock())."""
    if not P.get("danxia_blocks", 1):
        return danxia_caprock(h, zone, ocean, dx, P)
    return danxia_blocks(h, zone, ocean, dx, P, seed, trend)


def danxia_blocks(h, zone, ocean, dx, P, seed, trend):
    """Danxia mesas as at Danxiashan: massive red-sandstone blocks with flat
    or gently domed tops and sheer walls 100-200 m high, standing on flat
    valley floors and split by narrow gorges along two joint sets.
    Footprints come from the smoothed hill mass of the zone (broad blocks,
    not every interfluve), cut by the joints and cleaned of slivers; each
    block gets its own wall height; the ground between blocks drops towards
    the valley floor. Uses its own random stream (seed), so the map's other
    random draws are unchanged."""
    w = np.where(ocean, 0.0, zone)
    if w.max() <= 0.05:
        return h
    rng = np.random.default_rng([int(seed), 0xDA])
    n = h.shape[0]
    R = int(P.get("danxia_base_r", 600.0) / dx)
    base = ndimage.gaussian_filter(ndimage.minimum_filter(h, size=2 * R + 1), R / 2)
    base = np.minimum(base, h)
    hs = ndimage.gaussian_filter(h, P.get("danxia_smooth", 150.0) / dx)
    rel = np.maximum(hs - base, 0.0)
    relmax = ndimage.maximum_filter(rel, size=int(1500.0 / dx) | 1) + 1.0
    nz = spectral_noise(n, rng, beta=2.5, lmax=1500 / dx, lmin=250 / dx)
    F = rel / relmax + P.get("danxia_noise", 0.18) * nz
    mesa = (F > P.get("danxia_frac", 0.45)) & (w > 0.5) & (rel > P.get("danxia_min_rel", 25.0))
    # two joint sets, roughly along and across the structural trend, whose
    # direction drifts across the zone; each gorge wanders, varies in width,
    # runs a few hundred metres to a kilometre and dies out
    yy, xx = np.mgrid[0:n, 0:n] * dx
    zy, zx = (np.array(ndimage.center_of_mass(w > 0.5)) * dx) if (w > 0.5).any() else (n * dx / 2, n * dx / 2)
    yr, xr = yy - zy, xx - zx
    turn = spectral_noise(n, rng, beta=3.0, lmax=3500 / dx, lmin=1200 / dx) * P.get("danxia_joint_turn", 0.35)
    gorge = np.zeros_like(mesa)
    for ang, sp in ((trend + rng.uniform(-0.2, 0.2), P.get("danxia_joint_sp", 900.0)),
                    (trend + np.pi / 2 + rng.uniform(-0.25, 0.25), 1.2 * P.get("danxia_joint_sp", 900.0))):
        wob = spectral_noise(n, rng, beta=2.6, lmax=1000 / dx, lmin=200 / dx) * P.get("danxia_joint_wobble", 90.0)
        a = ang + turn
        u = xr * np.cos(a) + yr * np.sin(a) + wob + rng.uniform(0, sp)
        d = 0.5 * sp - np.abs((u / sp) % 1.0 - 0.5) * sp                # distance from the nearest joint (m)
        gw = P.get("danxia_gorge_w", 50.0) * np.clip(
            1.0 + 0.4 * spectral_noise(n, rng, beta=2.5, lmax=800 / dx, lmin=200 / dx), 0.5, 1.6)
        gate = spectral_noise(n, rng, beta=2.5, lmax=1200 / dx, lmin=300 / dx) > 0.0
        gorge |= (d < 0.5 * gw) & gate
    mesa &= ~gorge
    # weathered outlines: rounded corners, no grid-aligned edges
    mesa = ndimage.gaussian_filter(mesa.astype(np.float32), 2.0) > 0.5
    rr = np.hypot(*np.mgrid[-2:3, -2:3]) <= 2.0
    mesa = ndimage.binary_opening(mesa, structure=rr)
    lab, nl = ndimage.label(mesa)
    if nl == 0:
        return h
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1)) * dx * dx
    big = np.concatenate([[False], sizes >= P.get("danxia_min_area", 0.06e6)])
    mesa = big[lab]
    # per block: wall height and a top that keeps a little of the hill's
    # form. The red beds dip gently (one regional dip, across the strike):
    # each block is a cuesta, its wall highest on the up-dip side and its
    # top sloping down to a low step on the other, the way up.
    wall = np.concatenate([[0.0], P["danxia_cliff"] * rng.uniform(0.8, 1.5, nl)])[lab]
    dip = trend + math.pi / 2 + (math.pi if rng.uniform() < 0.5 else 0.0)
    pd = xx * math.cos(dip) + yy * math.sin(dip)
    idx = np.arange(1, nl + 1)
    p0 = np.concatenate([[0.0], ndimage.minimum(pd, lab, idx)])[lab]
    p1 = np.concatenate([[1.0], ndimage.maximum(pd, lab, idx)])[lab]
    q = np.clip((pd - p0) / np.maximum(p1 - p0, dx), 0.0, 1.0)
    top = base + wall * (1.0 - P.get("danxia_dip", 0.85) * q) + P.get("danxia_dome", 0.15) * rel
    # between the blocks the ground falls towards the valley floor; gorges
    # are cut to it
    low = base + P.get("danxia_low_keep", 0.35) * np.maximum(h - base, 0.0)
    low = np.where(gorge, base + 2.0, low)
    new = np.where(mesa, top, np.minimum(h, low))
    return h + w * (new - h)


def danxia_caprock(h, zone, ocean, dx, P):
    """Caprock mesas on red sandstone (Danxia landform). Inside `zone`
    (0..1), ground above a local cap level is lifted by danxia_cliff and its
    relief compressed to danxia_top, so hills become flat-topped mesas and
    buttes with sheer walls; ground below the cap stays as gorge and valley
    floors. The cap level follows the smoothed local terrain, so mesas form
    on every interfluve, not only on the highest ground."""
    w = np.where(ocean, 0.0, zone)
    if w.max() <= 0:
        return h
    sig = 800.0 / dx
    mean = ndimage.gaussian_filter(h, sig)
    relief = np.sqrt(np.maximum(ndimage.gaussian_filter(h * h, sig) - mean * mean, 1.0))
    cap = mean + P["danxia_cap"] * relief
    d = 2.0                                     # vertical width of the cap edge (m)
    t = smoothstep(cap, cap + d, h)
    top = cap + P["danxia_top"] * np.maximum(h - cap, 0.0)
    mesa = h + t * (top + P["danxia_cliff"] - h)
    return h + w * (mesa - h)


_CELL = 32.0      # metres per cell of the grids for the plain and the tower pattern
_TEX = 512        # side of the periodic roughness texture (texels)
_NH = 5           # low outline harmonics per tower
_NT = 256         # samples of the per-tower outline table (360 deg)

# Parameters, read as P.get(name, default) so params.py needs no entry.
KARST_DEFAULTS = {
    # tower population
    "karst_h_min": 40.0,          # tower height above the plain (m), truncated log-normal
    "karst_h_max": 200.0,         # (Guilin-Yangshuo: mostly 50-200 m; Ha Long islands 50-100 m, max ~200)
    "karst_h_med": 85.0,
    "karst_rel_cap": 0.65,        # and at most this share of the relief of the hills around the plain ...
    "karst_rel_win": 2500.0,      # ... within this distance (m): towers stay below the hill summits
    "karst_h_sigma": 0.42,
    "karst_r_min": 50.0,          # base radius (m) = height / aspect, clipped to [r_min, r_max]
    "karst_r_max": 260.0,
    "karst_aspect_min": 1.2,      # height / radius of isolated towers (cluster peaks x0.85); within
    "karst_aspect_max": 2.1,      # karst_max_slope_deg, or the towers are cut into cones
    "karst_cluster_h": 0.1,       # cluster peaks are up to this much taller
    # tower shape
    "karst_wall_deg": 70.0,       # steepest wall (lower part of the towers; textures stretch on steeper)
    "karst_dome_p": 2.3,          # isolated towers: H (1 - rho^p)^(1/q), haystack: round top, steep walls
    "karst_dome_q": 2.0,
    "karst_cone_p": 2.0,          # cluster peaks: rounded cones (p >= 2: no cusp at the summit)
    "karst_cone_q": 1.35,
    "karst_outline": 0.16,        # irregularity of the plan (share of the radius)
    "karst_flute": 0.02,          # vertical fluting of the walls (share of the radius)
    "karst_flute_len": 45.0,      # flute spacing along the wall (m)
    "karst_rough": 0.04,          # relative height roughness
    "karst_rough_len": 6.0,       # texel of the roughness texture (m)
    "karst_apron_h": 0.07,        # talus apron height at the wall foot (share of H) ...
    "karst_apron_w": 0.25,        # ... and its reach beyond the foot (share of R)
    "karst_multi_r": 110.0,       # towers broader than this (m) get 1-3 extra summits ...
    "karst_multi_drop": 0.82,     # ... and are lowered to this share of their height
    "karst_massif": 0.6,          # land clusters stand on this share of their averaged tower field ...
    "karst_massif_sigma": 70.0,   # ... averaged over this radius (m)
    "karst_ped_r": 1.4,           # island shoal under cluster towers: reach (share of R) ...
    "karst_ped_slope": 0.6,       # ... and the slope of its rim (max 1.5x this)
    # pattern
    "karst_density": 6.0,         # towers per km^2 where scattered (before thinning)
    "karst_cluster_density": 150.0,  # candidate intensity in clusters (saturated by the hard core)
    "karst_scale": 2600.0,        # wavelength of the cluster / corridor pattern (m)
    "karst_aniso": 1.7,           # elongation of clusters along a random strike
    "karst_cluster_frac": 0.28,   # share of the zone in clusters (fengcong) ...
    "karst_empty_frac": 0.3,      # ... and in empty plain; the rest has scattered towers
    "karst_relief_w": 0.5,        # denser karst where the old terrain was high
    "karst_k_cluster": 0.55,      # centre spacing / (R_i + R_j): < 1 overlaps into ridges
    "karst_k_scatter": 1.45,
    "karst_river_clear": 1.75,    # tower radii kept clear of the river mask ...
    "karst_river_corridor": 250.0,  # ... and a corridor (m) of reduced density beyond that
    # plain
    "karst_plain_win": 1600.0,    # window (m) of the local low level the plain is set to
    "karst_plain_lift": 0.0,      # added to the plain level (m)
    "karst_plain_floor": 1.0,     # the plain stays at least this high (m) on land
    "karst_bank_h": 1.5,          # near rivers the plain is at most this high above the bed (m) ...
    "karst_bank_slope": 0.01,     # ... rising this much per metre of distance from the river
    "karst_flatten": 1.0,         # 0..1, how far the zone is flattened to the plain
    "karst_zone_smooth": 150.0,   # the zone is smoothed by this (m) first
    # islands
    "karst_isl_h_scale": 0.75,    # island tower heights relative to land towers
    "karst_isl_r_scale": 0.8,     # smallest island radius relative to karst_r_min
    "karst_isl_density": 4.0,
    "karst_isl_cluster_density": 120.0,
    "karst_isl_scale": 2200.0,
    "karst_isl_cluster_frac": 0.3,
    "karst_isl_empty_frac": 0.35,
    "karst_isl_ped": 0.12,        # emergent pedestal at cluster cores (share of H above water) ...
    "karst_isl_emerge": 1.01,     # ... only where the cluster weight exceeds this (> 1: never)
    "karst_isl_channel": 160.0,   # open water between different clusters / single stacks (m)
    "karst_isl_shore_gap": 60.0,  # open water between islands and the mainland (m)
    "karst_isl_min_gap": 40.0,    # every lagoon must connect to the sea at least this wide (m)
    "karst_isl_fill_z": 0.8,      # height (m) of enclosed pockets that are filled in
    "karst_isl_fix_iter": 25,
}


def _getter(P):
    return lambda k: P.get(k, KARST_DEFAULTS[k])


# ---------------------------------------------------------------- helpers

def _bbox(mask, margin, shape):
    ys, xs = np.nonzero(mask)
    return (slice(max(0, ys.min() - margin), min(shape[0], ys.max() + margin + 1)),
            slice(max(0, xs.min() - margin), min(shape[1], xs.max() + margin + 1)))


def _block(a, f, how):
    """Reduce a 2-D array by f x f blocks (edge-padded)."""
    if f == 1:
        return a.astype(np.float64)
    ny, nx = a.shape
    a = np.pad(a, ((0, (-ny) % f), (0, (-nx) % f)), mode='edge')
    b = a.reshape(a.shape[0] // f, f, a.shape[1] // f, f)
    return getattr(b, how)(axis=(1, 3)).astype(np.float64)


def _coarse_coord(y, f):
    """Fine pixel coordinate -> coordinate on the f-times reduced grid."""
    return (y - 0.5 * (f - 1)) / f


def _resize(g, f, shape):
    """Bilinear, separable resize of a reduced grid back to `shape`."""
    if f == 1:
        return g[:shape[0], :shape[1]].copy()
    out = g
    for ax, n in enumerate(shape):
        c = np.clip(_coarse_coord(np.arange(n, dtype=np.float64), f), 0, g.shape[ax] - 1)
        i0 = np.minimum(c.astype(np.int64), g.shape[ax] - 2) if g.shape[ax] > 1 else np.zeros(n, np.int64)
        i1 = np.minimum(i0 + 1, g.shape[ax] - 1)
        w = c - i0
        if ax == 0:
            out = out[i0] * (1 - w)[:, None] + out[i1] * w[:, None]
        else:
            out = out[:, i0] * (1 - w)[None, :] + out[:, i1] * w[None, :]
    return out


def _sample(g, f, ys, xs, order=1):
    return ndimage.map_coordinates(g, [_coarse_coord(ys, f), _coarse_coord(xs, f)],
                                   order=order, mode='nearest')


def _noise(shape, rng, lmax, lmin, beta=2.0, aniso=None):
    n = max(shape)
    return spectral_noise(n, rng, beta=beta, lmax=lmax, lmin=lmin, pad=1.3, aniso=aniso)[:shape[0], :shape[1]]


def _wquantile(v, q):
    return float(np.quantile(v, q)) if v.size else 0.0


# ---------------------------------------------------------------- kernels

@njit(cache=True)
def _hard_core(ys, xs, R, k, grp, rgap, gap):
    """Greedy hard-core thinning in candidate order (positions and radii in
    metres). Towers of one cluster (same grp >= 0) must be k (R_i + R_j)
    apart, so they overlap into a massif; any other pair also needs a gap of
    `gap` between their footprints rgap (0 = no gap rule)."""
    n = ys.size
    acc = np.zeros(n, np.bool_)
    if n == 0:
        return acc
    reach = 2.0 * max(k.max() * R.max(), rgap.max() + 0.5 * gap) + 1.0
    cell = max(reach / 2.0, 1.0)
    y0 = ys.min()
    x0 = xs.min()
    gy = int((ys.max() - y0) / cell) + 1
    gx = int((xs.max() - x0) / cell) + 1
    head = -np.ones((gy, gx), np.int64)
    nxt = -np.ones(n, np.int64)
    s = int(reach / cell) + 1
    for i in range(n):
        iy = int((ys[i] - y0) / cell)
        ix = int((xs[i] - x0) / cell)
        ok = True
        for a in range(max(0, iy - s), min(gy, iy + s + 1)):
            for b in range(max(0, ix - s), min(gx, ix + s + 1)):
                j = head[a, b]
                while j >= 0:
                    d = math.hypot(ys[i] - ys[j], xs[i] - xs[j])
                    need = 0.5 * (k[i] + k[j]) * (R[i] + R[j])
                    if gap > 0.0 and not (grp[i] >= 0 and grp[i] == grp[j]):
                        need = max(need, rgap[i] + rgap[j] + gap)
                    if d < need:
                        ok = False
                        break
                    j = nxt[j]
                if not ok:
                    break
            if not ok:
                break
        if ok:
            acc[i] = True
            nxt[i] = head[iy, ix]
            head[iy, ix] = i
    return acc


@njit(cache=True)
def _tex(tex, u, v):
    n = tex.shape[0]
    fu = math.floor(u)
    fv = math.floor(v)
    a = u - fu
    b = v - fv
    i0 = int(fu) % n
    j0 = int(fv) % n
    i1 = (i0 + 1) % n
    j1 = (j0 + 1) % n
    return ((tex[j0, i0] * (1 - a) + tex[j0, i1] * a) * (1 - b)
            + (tex[j1, i0] * (1 - a) + tex[j1, i1] * a) * b)


@njit(cache=True)
def _raster(out, cy, cx, R, H, p, q, ped, apron, t_lo, t_fl, uo, vo, tex, dx, sw, apron_w, ped_r,
            ped_s, rough, rough_len, oy, ox):
    """Max-combine the towers into `out` (heights above the base, metres).
    Each tower: H * (1 - rho^p)^(1/q) (a super-ellipse dome), capped by a
    wall of slope sw from its foot, with rho = r / (R (1 + lo + fl)) where
    the outline tables lo (plan shape) and fl (fluting) are sampled at the
    azimuth. A concave talus apron (apron * H at the foot, out to
    (1 + apron_w) R) and a pedestal of ped * H out to ped_r R with a rim of
    slope ~ped_s (the submerged shoal under island clusters) follow the
    smooth outline only. Everything is combined with max, so overlapping
    towers form ridges with saddles between the peaks."""
    ny, nx = out.shape
    nt = t_lo.shape[1]
    for i in range(cy.size):
        gmax = 1.0
        for kk in range(nt):
            gk = 1.0 + max(t_lo[i, kk], 0.0) + max(t_fl[i, kk], 0.0)
            if gk > gmax:
                gmax = gk
        ext = 1.0 + apron_w
        if ped[i] > 0.0 and ped_r > ext:
            ext = ped_r
        reach = R[i] * gmax * ext
        rp = reach / dx
        y0 = max(0, int(cy[i] - rp) - 1)
        y1 = min(ny, int(cy[i] + rp) + 2)
        x0 = max(0, int(cx[i] - rp) - 1)
        x1 = min(nx, int(cx[i] + rp) + 2)
        ip = p[i]
        iq = 1.0 / q[i]
        ri = R[i]
        hi = H[i]
        for y in range(y0, y1):
            dy = (y - cy[i]) * dx
            for x in range(x0, x1):
                ddx = (x - cx[i]) * dx
                r = math.sqrt(dy * dy + ddx * ddx)
                if r >= reach:
                    continue
                u = (math.atan2(dy, ddx) / (2.0 * math.pi) + 0.5) * nt
                u0 = int(u)
                a = u - u0
                u0 = u0 % nt
                u1 = (u0 + 1) % nt
                gs = 1.0 + t_lo[i, u0] * (1.0 - a) + t_lo[i, u1] * a
                if gs < 0.4:
                    gs = 0.4
                rs = r / (ri * gs)
                # flutes on the walls only, fading out toward the summit
                wf = (rs - 0.35) / 0.5
                wf = 0.0 if wf < 0.0 else (1.0 if wf > 1.0 else wf * wf * (3.0 - 2.0 * wf))
                g = gs + wf * (t_fl[i, u0] * (1.0 - a) + t_fl[i, u1] * a)
                if g < 0.4:
                    g = 0.4
                re = ri * g
                rho = r / re
                z = 0.0
                if rho < 1.0:
                    zt = hi * (1.0 - rho ** ip) ** iq
                    wall = sw * (re - r)
                    if wall < zt:
                        zt = wall
                    tr = _tex(tex, (x + ox) * dx / rough_len + uo[i], (y + oy) * dx / rough_len + vo[i])
                    z = zt * (1.0 + rough * tr)
                if apron[i] > 0.0 and rs < 1.0 + apron_w:
                    t = (1.0 + apron_w - rs) / apron_w     # keeps rising a bit under the wall,
                    if t > 1.6:                            # so no ledge shows at the foot
                        t = 1.6
                    za = apron[i] * hi * t * t
                    if za > z:
                        z = za
                if ped[i] > 0.0 and rs < ped_r:
                    # steep-edged platform: rises at up to 1.5 ped_s from its rim
                    w = ri * gs * (ped_r - rs) * ped_s / (ped[i] * hi)
                    if w > 1.0:
                        w = 1.0
                    zp = ped[i] * hi * w * w * (3.0 - 2.0 * w)
                    if zp > z:
                        z = zp
                if z > out[y, x]:
                    out[y, x] = z


# ---------------------------------------------------------------- shared steps

def _pattern(shape_c, zw, cs, rng, scale, empty_frac, cluster_frac, aniso, extra=None):
    """Tower intensity pattern on the reduced grid (cs m/cell): a smooth
    score from anisotropic noise of wavelength ~scale (+ `extra`, e.g. the
    old relief), cut by quantiles over the zone into empty corridors,
    scattered towers and clusters. Returns presence E and cluster weight C
    (both 0..1)."""
    sc = scale / cs
    ang = rng.uniform(0, math.pi)
    s = _noise(shape_c, rng, sc, 0.22 * sc, beta=3.0, aniso=(ang, aniso))
    s += 0.45 * _noise(shape_c, rng, 0.35 * sc, 0.07 * sc, beta=2.0)
    if extra is not None:
        s += extra
    m = zw > 0.3
    v = s[m] if m.any() else s.ravel()
    qe = _wquantile(v, empty_frac)
    qc = _wquantile(v, 1.0 - cluster_frac)
    w = 0.12 * (v.std() + 1e-9)
    E = smoothstep(qe - w, qe + w, s)
    C = smoothstep(qc - w, qc + w, s)
    return E, C


def _texture(rng):
    """Periodic roughness texture (texel = karst_rough_len m)."""
    return spectral_noise(_TEX, rng, beta=2.2, lmax=24.0, lmin=2.5, pad=1.0).astype(np.float64)


def _heights(n, rng, P, scale=1.0):
    """Log-normal tower heights (m), truncated to [karst_h_min, karst_h_max]."""
    g = _getter(P)
    lo, hi = math.log(g("karst_h_min") * scale), math.log(g("karst_h_max") * scale)
    mu, sig = math.log(g("karst_h_med") * scale), g("karst_h_sigma")
    z = mu + sig * rng.standard_normal(n)
    for _ in range(4):
        bad = (z < lo) | (z > hi)
        if not bad.any():
            break
        z[bad] = mu + sig * rng.standard_normal(bad.sum())
    return np.exp(np.clip(z, lo, hi))


def _shape_attrs(n, c, R, rng, P, dx):
    """Dome exponents, outline tables, texture offsets. Isolated towers are
    boxy haystacks (steep walls, round top); cluster peaks are more conical.
    The outline tables hold the relative change of the radius around the
    tower (_NT samples over 360 deg): t_lo, low harmonics, makes the plan
    irregular; t_fl, a band of harmonics with wavelengths around
    karst_flute_len along the circumference, carves vertical buttresses and
    gullies into the walls."""
    g = _getter(P)
    jit = lambda: rng.uniform(0.85, 1.15, n)
    p = np.maximum((g("karst_dome_p") + (g("karst_cone_p") - g("karst_dome_p")) * c) * jit(), 2.0)
    q = np.maximum((g("karst_dome_q") + (g("karst_cone_q") - g("karst_dome_q")) * c) * jit(), 1.1)
    nf = _NT // 2 + 1
    k = np.arange(nf, dtype=np.float64)[None, :]
    lo = np.where((k >= 1) & (k <= _NH), g("karst_outline") * np.maximum(k, 1) ** -1.0, 0.0)
    lam = max(g("karst_flute_len"), 3.0 * dx)          # flute spacing (m)
    kf = 2 * math.pi * R[:, None] / lam                       # harmonic of that spacing
    band = np.exp(-0.5 * (np.log(np.maximum(k, 1) / kf) / 0.4) ** 2) * (k > _NH)
    fl = g("karst_flute") * band / np.sqrt(np.maximum((band ** 2).sum(1, keepdims=True), 1e-9))
    phase = rng.standard_normal((n, nf)) + 1j * rng.standard_normal((n, nf))
    tabs = []
    for amp in (lo, fl):
        coef = amp * phase / math.sqrt(2.0)
        coef[:, 0] = 0.0
        tabs.append(np.ascontiguousarray(np.fft.irfft(coef, n=_NT, axis=1) * (_NT / 2.0)))
    uo = rng.uniform(0, _TEX, n)
    vo = rng.uniform(0, _TEX, n)
    return p, q, tabs[0], tabs[1], uo, vo


def _candidates(lam_c, f, shape, dx, rng):
    """Inhomogeneous Poisson points (fine-pixel coords) with intensity
    lam_c (per km^2) on the reduced grid."""
    lmax = float(lam_c.max())
    if lmax <= 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    area = shape[0] * shape[1] * dx * dx / 1e6
    n = rng.poisson(lmax * area)
    ys = rng.uniform(0, shape[0] - 1, n)
    xs = rng.uniform(0, shape[1] - 1, n)
    lam = _sample(lam_c, f, ys, xs)
    keep = rng.random(n) * lmax < lam
    return ys[keep], xs[keep], lam[keep]


def _render(shape, T, dx, P, tex, oy, ox):
    g = _getter(P)
    out = np.zeros(shape, np.float64)
    if T["cy"].size == 0:
        return out
    rough = g("karst_rough") * min(1.0, 8.0 / dx)
    _raster(out, T["cy"], T["cx"], T["R"], T["H"], T["p"], T["q"], T["ped"], T["apron"], T["t_lo"],
            T["t_fl"], T["uo"], T["vo"], tex, float(dx), math.tan(math.radians(g("karst_wall_deg"))),
            g("karst_apron_w"), g("karst_ped_r"), g("karst_ped_slope"),
            rough, max(g("karst_rough_len"), dx / 4.0), float(oy), float(ox))
    return out


def _subset(T, m):
    return {k: v[m] for k, v in T.items()}


def _add_summits(T, rng, P, dx):
    """Broad towers (R > karst_multi_r) become multi-summit massifs: the
    tower is lowered and 1-3 narrower summits of up to its old height are
    set on it, off-centre. Children carry par = index of their tower."""
    g = _getter(P)
    n = T["cy"].size
    T["par"] = np.full(n, -1, np.int64)
    r0 = g("karst_multi_r")
    big = np.nonzero(T["R"] > r0)[0]
    if big.size == 0:
        return T
    nch = 1 + np.minimum((rng.random(big.size) * 3.0 * (T["R"][big] - r0) / max(g("karst_r_max") - r0, 1.0)
                          ).astype(np.int64), 2)
    par = np.repeat(big, nch)
    m = par.size
    ang = rng.uniform(0, 2 * math.pi, m)
    off = rng.uniform(0.25, 0.55, m) * T["R"][par] / dx
    C = {k: v[par].copy() for k, v in T.items()}
    C["cy"] += off * np.sin(ang)
    C["cx"] += off * np.cos(ang)
    C["R"] *= rng.uniform(0.45, 0.65, m)
    C["H"] *= rng.uniform(0.8, 1.0, m)
    if "Ha" in C:
        C["Ha"] = C["Ha"] * (C["H"] / T["H"][par])
    C["ped"][:] = 0.0
    C["apron"][:] = 0.0
    if "rgap" in C:
        C["rgap"][:] = 0.0
    C["p"], C["q"], C["t_lo"], C["t_fl"], C["uo"], C["vo"] = _shape_attrs(m, np.maximum(C["c"], 0.5), C["R"], rng, P, dx)
    C["par"] = par
    T["H"][big] *= g("karst_multi_drop")
    return {k: np.concatenate([T[k], C[k]]) for k in T}


# ---------------------------------------------------------------- tower karst

def tower_karst(h, zone, ocean, rivers_mask, dx, rng, P, info=None):
    """Tower karst (fenglin / fengcong) on land inside `zone` (0..1).

    h: heights (m, sea = h < 0); ocean: bool sea mask; rivers_mask: bool
    river channels / corridors (or None); dx: metres per pixel; rng: numpy
    Generator; P: parameters (see KARST_DEFAULTS). Returns new heights.

    The zone is first flattened into an alluvial plain: a smoothed minimum
    of the surroundings (window karst_plain_win), graded gently down to the
    bed of the nearest river; old valleys are filled up to it and only the
    river channels keep their bed. Towers are then placed by a
    variable-density hard-core (Poisson-disk) process driven by a smooth,
    anisotropic score field (plus the old relief, karst_relief_w): empty
    plain corridors, scattered isolated towers (fenglin: steep haystacks)
    and dense clusters (fengcong: rounded cones that overlap into serrated
    ridges and stand on a common massif with raised hollows between the
    peaks). Towers keep karst_river_clear radii clear of `rivers_mask`, with
    a lower density for karst_river_corridor m beyond, and stay off the sea.

    Works on any grid (dx m/px) but is meant for the 4 m grid after the fine
    erosion: threshold-slope or thermal passes afterwards would collapse the
    walls. `info`, if a dict, receives: towers (dict of per-tower arrays,
    positions in pixels of the `slices` window), slices, flat_w (plain
    weight), base (the flattened terrain) and tower_h (heights added)."""
    g = _getter(P)
    zone = np.clip(zone, 0.0, 1.0)
    zl = np.where(ocean, 0.0, zone)
    if zl.max() <= 0.01:
        return h
    r_max = g("karst_r_max")
    margin = int(math.ceil((g("karst_plain_win") + 2.5 * r_max + 3 * g("karst_massif_sigma")) / dx))
    sl = _bbox(zl > 0.01, margin, h.shape)
    hb = h[sl].astype(np.float64)
    ob = ocean[sl]
    zb = zl[sl]
    rb = rivers_mask[sl] if rivers_mask is not None else np.zeros_like(ob)
    shape = hb.shape
    f = max(1, int(round(_CELL / dx)))
    cs = f * dx

    # 1. the alluvial plain: a smoothed minimum of the surroundings, graded
    # gently down to the river level near rivers. Old valleys are filled up
    # to it (alluvium); only the river channels keep their lower bed.
    hc = _block(np.where(ob, 0.0, hb), f, "mean")
    oc = _block(ob, f, "max") > 0
    rc = _block(rb, f, "max") > 0
    win = max(3, int(round(g("karst_plain_win") / cs)) | 1)
    low = ndimage.minimum_filter(hc, size=win, mode='nearest')
    low = ndimage.gaussian_filter(low, 0.35 * win, mode='nearest')
    plain_c = low + g("karst_plain_lift")
    if rc.any():
        d_riv, (iy, ix) = ndimage.distance_transform_edt(~rc, return_indices=True)
        d_riv = d_riv * cs
        rlev = _block(np.where(rb, hb, np.inf), f, "min")[iy, ix]   # bed level of the nearest river
        plain_c = np.minimum(plain_c, rlev + g("karst_bank_h") + g("karst_bank_slope") * d_riv)
    else:
        d_riv = np.full(hc.shape, 1e9)
    plain = np.maximum(_resize(plain_c, f, shape), g("karst_plain_floor"))
    target = np.where(rb, np.minimum(hb, plain), plain)
    # the zone, smoothed, so a ragged zone edge does not leave a fringe of
    # half-flattened slivers
    zc = ndimage.gaussian_filter(_block(zb, f, "mean"), g("karst_zone_smooth") / cs, mode='nearest')
    wf = smoothstep(0.1, 0.6, _resize(zc, f, shape)) * g("karst_flatten")
    wf[ob] = 0.0
    base = hb + wf * (target - hb)

    # 2. tower pattern on the reduced grid
    rel = ndimage.gaussian_filter(hc - low, 0.1 * g("karst_scale") / cs)
    m = (zc > 0.3) & ~oc
    if m.any():
        rel = (rel - rel[m].mean()) / (rel[m].std() + 1e-9)
    E, C = _pattern(hc.shape, np.where(oc, 0.0, zc), cs, rng, g("karst_scale"),
                    g("karst_empty_frac"), g("karst_cluster_frac"), g("karst_aniso"),
                    g("karst_relief_w") * rel)
    d_sea = ndimage.distance_transform_edt(~oc) * cs if oc.any() else np.full(hc.shape, 1e9)
    corr = g("karst_river_corridor")
    taper = smoothstep(0.0, 1.0, (d_riv - g("karst_river_clear") * 100.0) / max(corr, 1.0))
    lam_s = g("karst_density")
    lam_c = g("karst_cluster_density")
    lam = smoothstep(0.15, 0.75, zc) * E * (lam_s + C * (lam_c - lam_s)) * taper
    lam[oc] = 0.0

    # 3. candidates, attributes, hard-core thinning
    ys, xs, _ = _candidates(lam, f, shape, dx, rng)
    n = ys.size
    c = np.clip(_sample(C, f, ys, xs), 0, 1)
    H = _heights(n, rng, P)
    H *= np.exp(0.18 * _sample(_noise(hc.shape, rng, 1500.0 / cs, 300.0 / cs), f, ys, xs))
    H = np.clip(H * (1.0 + g("karst_cluster_h") * c), g("karst_h_min"), g("karst_h_max"))
    # towers stay lower than the hill country around the plain (in Guilin
    # the ranges round the basin rise far above the towers)
    hill = np.where((zc < 0.25) & ~oc, hc, -np.inf)
    wr = max(3, int(round(g("karst_rel_win") / cs)) | 1)
    ref = ndimage.maximum_filter(hill, size=wr, mode='nearest')
    ref = np.where(np.isfinite(ref), ref, low + g("karst_h_max") / g("karst_rel_cap"))
    ref = ndimage.gaussian_filter(ref, 0.25 * wr, mode='nearest')
    cap = np.maximum(g("karst_h_min"), g("karst_rel_cap") * (ref - low))
    H = np.minimum(H, _sample(cap, f, ys, xs))
    asp = rng.uniform(g("karst_aspect_min"), g("karst_aspect_max"), n) * (1.0 - 0.15 * c)
    R = np.clip(H / asp, g("karst_r_min"), r_max)
    apron = np.full(n, g("karst_apron_h"))
    T = dict(cy=ys, cx=xs, R=R, H=H, ped=np.zeros(n), apron=apron, c=c)
    T["p"], T["q"], T["t_lo"], T["t_fl"], T["uo"], T["vo"] = _shape_attrs(n, c, R, rng, P, dx)
    # outer footprint: the apron edge
    foot = R * (1.0 + T["t_lo"].max(axis=1)) * (1.0 + g("karst_apron_w"))
    ok = ((_sample(d_riv, f, ys, xs) >= np.maximum(g("karst_river_clear") * R, foot + 2 * dx))
          & (_sample(d_sea, f, ys, xs) >= foot + 2 * cs))
    k = g("karst_k_scatter") + (g("karst_k_cluster") - g("karst_k_scatter")) * c
    sel = np.nonzero(ok)[0]
    acc = _hard_core(ys[sel] * dx, xs[sel] * dx, R[sel], k[sel], np.full(sel.size, -1, np.int64),
                     R[sel], 0.0)
    T = _add_summits(_subset(T, sel[acc]), rng, P, dx)

    # 4. raster and combine. Clusters stand on a common massif: the tower
    # field averaged over ~karst_massif_sigma, so the hollows between the
    # peaks (cockpits) are raised and the cluster rises from the plain as
    # one rugged block
    tex = _texture(rng)
    tw = _render(shape, T, dx, P, tex, sl[0].start, sl[1].start)
    if g("karst_massif") > 0:
        fm = max(1, int(round(8.0 / dx)))                  # on a ~8 m grid: smooth when resized
        tm = ndimage.gaussian_filter(_block(tw, fm, "mean"), g("karst_massif_sigma") / (fm * dx), mode='nearest')
        w = ndimage.gaussian_filter(C * smoothstep(0.0, 150.0, d_riv) * smoothstep(0.0, 150.0, d_sea),
                                    60.0 / cs, mode='nearest')
        tm *= g("karst_massif") * _resize(w, f, shape)[::fm, ::fm]
        tw = np.maximum(tw, _resize(tm, fm, shape))
    tw[ob] = 0.0
    tw[rb] = 0.0
    out = h.astype(np.float64, copy=True)
    out[sl] = base + tw
    if info is not None:
        info.update(towers=T, slices=sl, flat_w=wf, base=base, tower_h=tw)
    return out


# ---------------------------------------------------------------- karst islands

_CROSS = ndimage.generate_binary_structure(2, 1)
_SQUARE = np.ones((3, 3), bool)


def _octagon(mask, r, erode):
    """Erosion (or dilation) by an octagon of radius ~r px, as alternating
    3x3 cross and square steps: much faster than a disk footprint."""
    for i in range(max(1, int(round(r)))):
        st = _SQUARE if i % 2 else _CROSS
        mask = (ndimage.binary_erosion(mask, st, border_value=1) if erode
                else ndimage.binary_dilation(mask, st))
    return mask


def _reach(water, r, open_edge):
    """Water reachable from the open-sea border cells by a vessel 2 r px
    wide: (core = where its centre fits, reached water)."""
    core = _octagon(water, r, True)
    lab, n = ndimage.label(core)
    if n == 0:
        return core, np.zeros_like(water)
    ids = np.unique(lab[open_edge & core])
    ids = ids[ids > 0]
    if ids.size == 0:
        ids = np.array([int(np.argmax(np.bincount(lab.ravel())[1:])) + 1])
    keep = np.zeros(n + 1, bool)
    keep[ids] = True
    return core, _octagon(keep[lab], r, False) & water


def _per_label(lab, nl, mask):
    """For labels 1..nl: does any pixel of the label lie in mask?"""
    out = np.bincount(lab[mask & (lab > 0)], minlength=nl + 1) > 0
    out[0] = False
    return out


def karst_islands(h, zone, ocean, dx, rng, P, info=None):
    """Karst towers rising out of the sea inside `zone` (Ha Long Bay).
    Arguments as for tower_karst; returns new heights.

    Each tower stands on the sea floor and rises karst_isl_h_scale times a
    land-tower height above the water, with its steep wall through the
    waterline (the talus apron and the shoal under cluster towers stay
    submerged, so there are no barely-dry ledges). Towers come in clusters,
    whose overlapping towers form multi-peak islands, and as scattered
    single stacks; different clusters and single stacks keep
    karst_isl_channel m of open water between their footprints, and
    karst_isl_shore_gap m from the mainland. Afterwards every water body
    that the towers cut off from the open sea (no path at least
    karst_isl_min_gap wide) is reopened by removing its lowest bounding
    tower; pockets that are still cut off become dry floors at
    karst_isl_fill_z. Water already cut off before is left alone.

    Island land is above 0 m, but stacks under ~0.01 km^2 at the waterline
    exist: rerun the sea mask with a smaller min_island than
    coast.sea_from_contour's default, or they are sunk. `info` receives
    towers, slices, removed (towers dropped) and filled_px."""
    g = _getter(P)
    zone = np.clip(zone, 0.0, 1.0)
    zs = np.where(ocean, zone, 0.0)
    if zs.max() <= 0.01:
        return h
    r_max = g("karst_r_max")
    ped_r = g("karst_ped_r")
    chan = g("karst_isl_channel")
    margin = int(math.ceil((2 * ped_r * r_max + chan + 200.0) / dx))
    sl = _bbox(zs > 0.01, margin, h.shape)
    hb = h[sl].astype(np.float64)
    ob = ocean[sl]
    zb = zs[sl]
    shape = hb.shape
    f = max(1, int(round(_CELL / dx)))
    cs = f * dx

    zc = _block(zb, f, "mean")
    landc = _block(~ob, f, "max") > 0
    d_land = ndimage.distance_transform_edt(~landc) * cs if landc.any() else np.full(zc.shape, 1e9)
    E, C = _pattern(zc.shape, np.where(landc, 0.0, zc), cs, rng, g("karst_isl_scale"),
                    g("karst_isl_empty_frac"), g("karst_isl_cluster_frac"), g("karst_aniso"))
    lam_s = g("karst_isl_density")
    lam_c = g("karst_isl_cluster_density")
    lam = smoothstep(0.15, 0.75, zc) * E * (lam_s + C * (lam_c - lam_s))
    lam[landc] = 0.0
    lab_c, _ = ndimage.label(C > 0.5)

    ys, xs, _ = _candidates(lam, f, shape, dx, rng)
    n = ys.size
    c = np.clip(_sample(C, f, ys, xs), 0, 1)
    grp = _sample(lab_c.astype(np.float64), f, ys, xs, order=0).astype(np.int64) - 1
    iy = np.clip(np.round(ys).astype(np.int64), 0, shape[0] - 1)
    ix = np.clip(np.round(xs).astype(np.int64), 0, shape[1] - 1)
    depth = np.maximum(-hb[iy, ix], 0.5)
    sw = math.tan(math.radians(g("karst_wall_deg")))
    Ha = _heights(n, rng, P, g("karst_isl_h_scale"))
    Ha *= np.exp(0.18 * _sample(_noise(zc.shape, rng, 1500.0 / cs, 300.0 / cs), f, ys, xs))
    asp = rng.uniform(g("karst_aspect_min"), g("karst_aspect_max"), n) * (1.0 - 0.2 * c)
    R = np.clip(Ha / asp, g("karst_r_min") * g("karst_isl_r_scale"), r_max) + depth / sw
    Ht = Ha + depth
    # pedestal: a submerged shoal (top >= 1.5 m deep) under cluster towers.
    # Optionally (karst_isl_emerge < 1) it emerges at cluster cores as a
    # platform at >= 4 m; never as a barely-dry flat at the waterline.
    pc = smoothstep(0.55, 0.95, c)
    emerg = pc > g("karst_isl_emerge")
    z_top = np.where(emerg, 4.0 + g("karst_isl_ped") * Ha * pc,
                     -depth + np.maximum(depth - 1.5, 0.0) * smoothstep(0.2, 0.6, c))
    ped = np.where(c > 0.2, (z_top + depth) / Ht, 0.0)
    # the apron (whose top under the wall is 1.6^2 times its nominal height)
    # stays at least 0.5 m under water, so the waterline is on the cliff
    apron = np.minimum(g("karst_apron_h") * Ht, np.maximum(depth - 0.5, 0.0) / 2.56) / Ht
    T = dict(cy=ys, cx=xs, R=R, H=Ht, ped=ped, apron=apron, c=c, Ha=Ha, grp=grp)
    T["p"], T["q"], T["t_lo"], T["t_fl"], T["uo"], T["vo"] = _shape_attrs(n, c, R, rng, P, dx)
    # footprint radius at the waterline (upper bound)
    T["rgap"] = R * (1.0 + (T["t_lo"] + T["t_fl"]).max(axis=1)) * np.where(emerg, ped_r, 1.0)
    ok = (_sample(d_land, f, ys, xs) >= T["rgap"] + g("karst_isl_shore_gap")) & ob[iy, ix]
    k = g("karst_k_scatter") + (g("karst_k_cluster") - g("karst_k_scatter")) * c
    sel = np.nonzero(ok)[0]
    acc = _hard_core(ys[sel] * dx, xs[sel] * dx, R[sel], k[sel], grp[sel], T["rgap"][sel], chan)
    T = _add_summits(_subset(T, sel[acc]), rng, P, dx)

    tex = _texture(rng)
    water0 = hb < 0
    rv = 0.5 * g("karst_isl_min_gap") / dx                  # vessel half-width (px)
    edge = np.zeros(shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    _, reach0 = _reach(water0, rv, edge & water0)
    keep = np.ones(T["cy"].size, bool)
    removed = 0
    for _ in range(int(g("karst_isl_fix_iter"))):
        hn = hb + _render(shape, _subset(T, keep), dx, P, tex, sl[0].start, sl[1].start)
        water = hn < 0
        core, reach = _reach(water, rv, edge & water)
        lab, nl = ndimage.label(water & ~reach & reach0, structure=_SQUARE)  # cut off by the towers
        if nl == 0:
            break
        has_core = _per_label(lab, nl, core)
        if not has_core.any():
            break
        # reopen every cut-off lagoon (water a vessel fits in): drop the
        # lowest tower whose footprint touches it
        lag = np.where(has_core[lab], lab, 0)
        best = {}
        for i in np.nonzero(keep & (T["rgap"] > 0))[0]:
            rp = int(T["rgap"][i] / dx) + 3
            y, x = int(T["cy"][i]), int(T["cx"][i])
            win = lag[max(0, y - rp):y + rp + 1, max(0, x - rp):x + rp + 1]
            for li in np.unique(win[win > 0]):
                if li not in best or T["Ha"][i] < T["Ha"][best[li]]:
                    best[li] = i
        if not best:
            break
        drop = np.unique(list(best.values()))
        keep[drop] = False
        keep[np.isin(T["par"], drop)] = False
        removed += drop.size
    else:
        hn = hb + _render(shape, _subset(T, keep), dx, P, tex, sl[0].start, sl[1].start)
    # what is still cut off and either has no connection to the sea at all
    # or is a lagoon that could not be reopened becomes a dry floor at
    # karst_isl_fill_z (a cleft or doline between the towers). Narrow inlets
    # that do connect to the sea stay water.
    water = hn < 0
    core, reach = _reach(water, rv, edge & water)
    lab, nl = ndimage.label(water & reach0 & ~reach, structure=_SQUARE)
    filled = 0
    if nl:
        conn = _per_label(lab, nl, ndimage.binary_dilation(reach, _SQUARE))
        bad = ~conn | _per_label(lab, nl, core)
        bad[0] = False
        fill = bad[lab]
        hn = np.where(fill, np.maximum(hn, g("karst_isl_fill_z")), hn)
        filled = int(fill.sum())
    T = _subset(T, keep)
    out = h.astype(np.float64, copy=True)
    out[sl] = hn
    if info is not None:
        info.update(towers=T, slices=sl, removed=removed, filled_px=filled)
    return out
