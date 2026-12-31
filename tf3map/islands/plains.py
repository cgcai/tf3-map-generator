"""Transgression, Holocene inlet infill, zoned relief raise, alluvial plains, coast crenulation, and 4 m plain texture."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import ndimage

from ..common import PX_FINE, UPSAMPLE, log
from ..grid_utils import largest_component
from ..kernels import diffuse, flow_routing, hand, priority_flood, sea_geodesic
from ..noise import smoothstep, spectral_noise
from ..stages import resample
from ._common import _bed_fall, _flow_length, _main_water, _open_noisy, _rng


def transgress_islands(
    h: np.ndarray,
    ocean_p: np.ndarray,
    sea_frac: float,
    land_extra: np.ndarray,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sea-level rise to *sea_frac* of the map under water, counting *land_extra*
    (the volcano to come) as land. Returns ``(heights, ocean, rise)``."""
    ny, nx = h.shape
    hf, _, _ = priority_flood(h.ravel(), ocean_p.ravel(), ny, nx, 1e-4)
    hf = hf.reshape(h.shape)
    vals = hf[~land_extra]
    q = float(np.clip(sea_frac * h.size / max(vals.size, 1), 0.0, 1.0))
    rise = float(np.clip(np.quantile(vals, q), P["slr_min"], P["slr_max"]))
    ocean = hf < rise
    return np.where(ocean, h, hf) - rise, ocean, rise


def inlet_infill(
    hc: np.ndarray,
    ocean: np.ndarray,
    drowned: np.ndarray,
    plain: np.ndarray,
    dxc: float,
    seed: int,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Holocene infill after the rise: strand plains, bay-head plains, narrow
    dead-end arms silted up beyond a cove, and closed-off water filled."""
    ny, nx = hc.shape
    rng = _rng(seed, 0xBA1)
    h = hc.copy()
    oc = ocean.copy()
    z0 = P["infill_z0"]
    # Irregular coves left at the ends of fills and arms.
    on_rng = _rng(seed, 0xBA2)
    onz = spectral_noise(ny, on_rng, beta=2.4, lmax=900 / dxc, lmin=120 / dxc, pad=1.3)
    onz /= float(onz.std()) + 1e-9

    # (0) Strand plain, where it joins land that stayed dry.
    fill = drowned & (plain > 0.5)
    lab, nl = ndimage.label(fill, structure=np.ones((3, 3)))
    if nl:
        touch = np.unique(lab[ndimage.binary_dilation(~oc, structure=np.ones((3, 3))) & fill])
        fill = np.isin(lab, touch[touch > 0])

    # (1) Bay-head plains in front of valleys draining >= bay_a_min.
    hf, order, _ = priority_flood(h.ravel(), oc.ravel(), ny, nx, 1e-4)
    rcv, _, A = flow_routing(hf, oc.ravel(), order, ny, nx, dxc)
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
            d_l = P["bay_depth_max"]           # bay is shorter than L
        else:
            d_l = min(float(np.quantile(dw[ring], 0.9)), P["bay_depth_max"])
        f = ow & dwn & (dw <= d_l) & (gd < 1.6 * L)
        f = _open_noisy(f, P["bay_open"] / 2 / dxc, onz[y0:y1, x0:x1]) | (f & (gd < 2.5 * dxc))
        lab, _ = ndimage.label(f)
        if lab[ry - y0, rx - x0] == 0:
            continue
        f = lab == lab[ry - y0, rx - x0]
        if f.sum() < min_px:
            continue
        fill[y0:y1, x0:x1] |= f
        taken[y0:y1, x0:x1] |= ndimage.binary_dilation(f, iterations=2)
    # Round the fills' outline.
    fill = ((ndimage.gaussian_filter(fill.astype(np.float64), 1.5) > 0.5) | fill) & oc & drowned
    fill = ndimage.binary_opening(fill, iterations=1) | (fill & ndimage.binary_erosion(fill))
    # Keep a channel of at least isl_channel_min open to other islands.
    main_m = largest_component(~ocean, conn8=True)
    other = ~ocean & ~main_m
    if other.any():
        fill &= ndimage.distance_transform_edt(~other) * dxc >= P["isl_channel_min"]
    oc &= ~fill

    # (2) Narrow dead-end arms beyond a short cove (never straits between islands).
    wide = _open_noisy(oc, P["infill_w"] / 2 / dxc, onz)
    narrow = oc & ~wide
    if narrow.any():
        seeds = np.flatnonzero(wide.ravel())
        gd = sea_geodesic(oc, np.zeros(oc.shape), seeds.astype(np.int64), dxc, 1.0)
        lab_l, _ = ndimage.label(~oc, structure=np.ones((3, 3)))
        lab_n, nn = ndimage.label(narrow, structure=np.ones((3, 3)))
        dil = ndimage.grey_dilation(lab_l, size=3)
        ero = -ndimage.grey_dilation(-np.where(lab_l > 0, lab_l, 1 << 30), size=3)
        lo = ndimage.minimum(np.where(narrow, ero, 1 << 30), lab_n, np.arange(1, nn + 1))
        hi = ndimage.maximum(np.where(narrow, dil, 0), lab_n, np.arange(1, nn + 1))
        strait = np.concatenate([[False], np.asarray(hi) > np.asarray(lo)])
        arm = narrow & ~strait[lab_n] & (gd > P["infill_cove"])
        fill |= arm
        oc &= ~arm

    # (3) Water cut off from the sea.
    main = _main_water(oc)
    fill |= oc & ~main
    oc = main
    d_sea = ndimage.distance_transform_edt(~oc) * dxc
    h = np.where(fill, np.maximum(z0 + P["infill_grad"] * np.minimum(d_sea, 2500.0), np.minimum(h, 0.0)), h)
    return h, oc, fill


def _raise_relief_zoned(
    hc: np.ndarray,
    order: np.ndarray,
    rcv: np.ndarray,
    A: np.ndarray,
    zones: Mapping[str, Any],
    keep: np.ndarray,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Scale height above nearest drainage with *k* varying across the spine,
    flanks, and outer rolling foothills; valley floors, plains, and *keep* stay."""
    hd = hand(hc.ravel(), order, rcv, A.ravel(), P["relief_a_ch"]).reshape(hc.shape)
    near = smoothstep(P["relief_near_lo"], P["relief_near_hi"], zones["spine"])
    k_out = P["relief_k_hill"] + (P["relief_k_near"] - P["relief_k_hill"]) * near
    kk = k_out + (P["relief_k_mtn"] - k_out) * zones["mtn"]
    kk = np.where(keep, 1.0, kk)
    hc = hc + (kk - 1.0) * np.maximum(hd, 0.0)
    log(f"relief raised above the drainage: max {hc.max():.0f} m")
    return hc


def _relax_plain(
    hc: np.ndarray,
    ocean_c: np.ndarray,
    fill: np.ndarray,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Relax the fill surface towards a harmonic surface between beach level
    and hill feet so opposing shore distances leave no roof-ridge creases."""
    plain = (hc < fill) & ~ocean_c
    b = np.where(plain, fill, np.where(ocean_c, P["infill_z0"], np.minimum(hc, fill + 3.0)))
    b = np.ascontiguousarray(b, dtype=np.float64)
    coef = np.where(plain, 0.24, 0.0)
    diffuse(b, ~plain, coef, int(P["fill_relax_n"]))
    return np.where(plain, b, fill)


def _fans(
    hc: np.ndarray,
    ocean_c: np.ndarray,
    fill: np.ndarray,
    dxc: float,
    P: Mapping[str, Any],
    rcv: np.ndarray | None = None,
    A: np.ndarray | None = None,
) -> np.ndarray:
    """Alluvial fans where valleys draining >= ``fan_a_min`` open onto the plain."""
    ny, nx = hc.shape
    if rcv is None or A is None:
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


def _knolls(
    h: np.ndarray,
    plain: np.ndarray,
    d_sea: np.ndarray,
    d_hill: np.ndarray,
    zones: Mapping[str, Any],
    dxc: float,
    P: Mapping[str, Any],
    seed: int,
) -> np.ndarray:
    """Clustered low hills / inselbergs scattered on the broad plains."""
    rng = _rng(seed, 0xC0A)
    ny, nx = h.shape
    ok = plain & (d_hill > 450.0) & (d_sea > 350.0) & (zones["endlow"] < 0.2)
    out = np.full(h.shape, -np.inf)
    n = int(rng.poisson(ok.sum() * dxc * dxc / 1e6 * P["knoll_density"]))
    cells = np.flatnonzero(ok.ravel())
    if n == 0 or cells.size == 0:
        return out
    placed: list[tuple[int, int]] = []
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


def _plain_channels(
    h: np.ndarray,
    ocean_c: np.ndarray,
    plain: np.ndarray,
    d_sea: np.ndarray,
    dxc: float,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Carve shallow dry swales across the plain whose beds fall monotonically to the sea."""
    ny, nx = h.shape
    hf, order, _ = priority_flood(h.ravel(), ocean_c.ravel(), ny, nx, 1e-4)
    rcv, _, A = flow_routing(hf, ocean_c.ravel(), order, ny, nx, dxc)
    A = A.reshape(h.shape)
    ch = plain & (A >= P["plain_ch_a"])
    if not ch.any():
        return h
    dep = np.minimum(P["plain_ch_d0"] + P["plain_ch_dk"] * np.sqrt(A / 1e6), P["plain_ch_d_max"])
    dep = np.where(ch, dep * smoothstep(60.0, 450.0, d_sea), 0.0)
    cut = np.minimum(ndimage.gaussian_filter(dep, 2.2) * 5.5, ndimage.maximum_filter(dep, 9))
    out = np.where(plain, h - cut, h)
    o = np.ascontiguousarray(out, dtype=np.float64).ravel().copy()
    _bed_fall(o, rcv, order, (plain & ~ocean_c).ravel())
    out = o.reshape(h.shape)
    return np.where(ocean_c, h, np.maximum(out, np.minimum(h, 0.4)))


def alluvial_fill(
    hc: np.ndarray,
    ocean_c: np.ndarray,
    zones: Mapping[str, Any],
    dxc: float,
    P: Mapping[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build coastal and valley plains as a relaxed alluvial fill with piedmont
    apron, swells, fans, inselberg knolls, and shallow dry channels.

    Returns ``(heights, plain_weight)`` (does not mutate *hc*).
    """
    nc = hc.shape[0]
    rng = _rng(seed, 0xF11)
    land = ~ocean_c
    # Inland rise follows drainage path length so basins grade through their outlets.
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), nc, nc, 1e-4)
    rcv, dr, A = flow_routing(hf, ocean_c.ravel(), order, nc, nc, dxc)
    d = _flow_length(order, rcv, dr, ocean_c.ravel()).reshape(hc.shape)
    d = ndimage.gaussian_filter(np.minimum(d, 6000.0), 2.0)
    d = np.where(land, np.maximum(d, ndimage.distance_transform_edt(land) * dxc), 0.0)
    big = spectral_noise(nc, rng, beta=3.0, lmax=6000 / dxc, lmin=1500 / dxc, pad=1.3)
    und = spectral_noise(nc, rng, beta=3.0, lmax=1500 / dxc, lmin=300 / dxc, pad=1.3)
    sig = zones["main"]["sig"]
    windward = smoothstep(-200.0, 400.0, sig * zones["d_sp"]) * zones["main_land"]
    g = P["fill_plain_grad"] * np.clip(1.0 + 0.5 * big, 0.25, 1.9) * (1.0 - 0.5 * windward)
    low = smoothstep(0.25, 0.75, ndimage.gaussian_filter(zones["low"], 12.0))
    inland = smoothstep(150.0, 1500.0, d)
    fill = (
        P["infill_z0"]
        + g * np.minimum(d, 4000.0)
        + P["fill_low_boost"] * low * inland
        + P["basin_undulation"] * und * smoothstep(100.0, 500.0, d)
    )
    ex = hc - fill
    # Colluvial apron rising concavely towards the hills.
    hill = land & (ex > 3.0)
    d_h = ndimage.distance_transform_edt(~hill) * dxc
    fill = fill + P["fill_apron_h"] * np.exp(-d_h / P["fill_apron_l"]) * smoothstep(0.0, 200.0, d)
    fill = _relax_plain(hc, ocean_c, fill, P)
    # Plain's own relief: piedmont apron, broad swells, and alluvial fans.
    sw = spectral_noise(nc, rng, beta=2.8, lmax=2500 / dxc, lmin=900 / dxc, pad=1.3)
    sw /= float(sw.std()) + 1e-9
    fill = (
        fill
        + P["piedmont_h"] * np.exp(-d_h / P["piedmont_l"]) * smoothstep(100.0, 700.0, d)
        + P["plain_swell_c"] * sw * smoothstep(150.0, 800.0, d)
    )
    fill = fill + _fans(hc, ocean_c, fill, dxc, P, rcv=rcv, A=A)
    ex = hc - fill
    t = np.clip(ex / P["fill_foot_h"], 0.0, 1.0)
    s = t * t * (3.0 - 2.0 * t)
    out = np.where(ex < 0.0, fill, fill + ex * s)
    # Thin hill remnants (spur tips left standing in the plain) worn down to low ridges.
    hillm = land & (ex > 2.0)
    thin = hillm & ~ndimage.binary_dilation(ndimage.binary_erosion(hillm, iterations=3), iterations=4)
    out = np.where(thin, fill + np.minimum(ex, 12.0) * s, out)
    out = np.maximum(out, _knolls(out, ex < 0.0, d, d_h, zones, dxc, P, seed))
    out = np.where(land, out, hc)
    # On islets, plains stay as shore aprons rather than filling interior bowls.
    sat_in = zones["sat_land"] & ~zones["main_land"] & land & (d > P["sat_fill_d"])
    out = np.where(sat_in, hc, out)
    of, _, _ = priority_flood(np.ascontiguousarray(out).ravel(), ocean_c.ravel(), nc, nc, P["fill_pond_grad"] * dxc)
    out = np.where(land & (s < 0.5) & ~sat_in, of.reshape(out.shape), out)
    out = _plain_channels(out, ocean_c, land & (s < 0.5), d, dxc, P)
    w = np.where(land, np.where(out > fill + 2.0, np.minimum(1.0 - s, 0.3), 1.0 - s), 0.0)
    w = np.where(sat_in, 0.0, w)
    return out, w


def crenulate_coast(
    hc: np.ndarray,
    ocean_c: np.ndarray,
    w: np.ndarray,
    zones: Mapping[str, Any],
    dxc: float,
    P: Mapping[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Crenulate plain shores with band-limited coves/points, small rocky spur
    headlands, and short funnel notches at valley mouths."""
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
    out = np.where(near_l | near_o, hc + P["cren_h"] * (nz + 0.3) * np.clip(fade, 0.0, 1.0), hc)
    # Spurs running out to small rocky headlands.
    hill = mainl & (hc > 25.0)
    d_hill, (iy, ix) = ndimage.distance_transform_edt(~hill, return_indices=True)
    d_hill = d_hill * dxc
    spur = (near_l | near_o) & (d_hill < P["cren_spur"]) & (nz > 0.3)
    rise = np.clip(hc[iy, ix] * 0.25 * (1.0 - d_hill / P["cren_spur"]), 0.0, 15.0)
    out = np.where(spur, np.maximum(out, np.minimum(rise, 2.0 + 0.04 * (P["cren_spur"] - d_hill))), out)
    # Valley-mouth notches where drainage reaches the plain's shore.
    hf, order, _ = priority_flood(hc.ravel(), ocean_c.ravel(), ny, nx, 1e-4)
    rcv, _, A = flow_routing(hf, ocean_c.ravel(), order, ny, nx, dxc)
    A = A.reshape(hc.shape)
    mouth = near_l & (d_sea <= dxc * 1.5) & (A >= P["cren_mouth_a"])
    if mouth.any():
        lab, nl = ndimage.label(mouth, structure=np.ones((3, 3)))
        pts = ndimage.maximum_position(A, lab, np.arange(1, nl + 1))
        notch = np.zeros(hc.shape, bool)
        for py, px_ in pts:
            c = py * nx + px_
            path = [c]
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
    # One connected sea: enclosed dips below 0 become land again.
    wet = out < 0.0
    lab, _ = ndimage.label(wet, structure=np.ones((3, 3)))
    sea_ids = np.unique(lab[ocean_c & wet])
    oc = np.isin(lab, sea_ids[sea_ids > 0]) & wet
    out = np.where(~oc & (out < 0.3), np.maximum(out, 0.3), out)
    out = np.where(oc & ~ocean_c, np.minimum(out, -0.6), out)
    return out, oc


def plain_texture(
    h: np.ndarray,
    ocean: np.ndarray,
    fpw: np.ndarray,
    nc: int,
    seed: int,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Low relief on the 4 m plains (< ~2.5% slope): shore-parallel beach-ridge
    stripes near the coast and faint undulation further inland."""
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
