"""Island coastal and marine features: tombolos, channels, islet pads/aprons, sea karst, hong lagoon island, coral cays."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import ndimage

from ..common import PX_FINE
from ..grid_utils import largest_component
from ..params import KARST_DEFAULTS
from ..noise import smoothstep, spectral_noise
from ._common import _edge_dist, _main_water, _rng


def tombolos(
    h: np.ndarray,
    ocean: np.ndarray,
    avoid: np.ndarray | None,
    px: float,
    P: Mapping[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int, list[tuple[float, float]]]:
    """Tie up to ``tombolo_n`` islets to a bigger island with a broad, gently
    bowed sandy isthmus (never cutting off part of the sea or entering *avoid*)."""
    rng = _rng(seed, 0x70B)
    land = ~ocean
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    if nl < 2:
        return h, ocean, 0, []
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    order = np.argsort(-sizes)
    big = [int(b) for b in order[:3] if sizes[b] * px * px > 4e6] or [int(order[0])]

    def _elong(i: int) -> float:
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
    necks: list[tuple[float, float]] = []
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
        # Broad sandy isthmus with room for a town (Phi Phi Don, Ton Sai).
        w_mid = rng.uniform(1.0, 1.3) * P["tombolo_isthmus_w"]
        flare = P["tombolo_flare"]
        crest_h = P["tombolo_h"] * rng.uniform(0.85, 1.25)
        wmax = w_mid * flare
        a = a - dirv * 0.5 * w_mid / px
        b = b + dirv * 0.5 * w_mid / px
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
        zb = np.full(Yw.shape, -1e9)
        for (py_, px2), wi, ci in zip(pts, ws, cs):
            dd = np.hypot(Yw - py_, Xw - px2) * px
            zb = np.maximum(zb, ci * (1.0 - (dd / wi) ** 4))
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
        dn_ = spectral_noise(max(zb.shape), rng, beta=2.4, lmax=220 / px, lmin=30 / px)[:zb.shape[0], :zb.shape[1]]
        zb = np.where(
            zb > 0.0,
            zb + P["tombolo_dune_h"] * np.clip(dn_, -1.0, 2.0) * np.clip(zb / max(crest_h, 1e-6) - 0.25, 0.0, 1.0),
            zb,
        )
        side_n = h.shape[0] - 1
        ke = P["isl_edge_keep"] / px
        if (zb > 0.0).any():
            yb, xb = np.nonzero(zb > 0.0)
            if min((yb + y0).min(), (xb + x0).min(), side_n - (yb + y0).max(), side_n - (xb + x0).max()) < ke:
                continue
        hn = h.copy()
        hn[y0:y1, x0:x1] = np.maximum(h[y0:y1, x0:x1], zb)
        on = ocean & (hn < 0)
        if (main_before & ~_main_water(on) & on).any():
            continue
        h, ocean = hn, on
        main_before = _main_water(ocean)
        nb += 1
        necks.append((float(pts[80, 1]) * px, float(pts[80, 0]) * px))
    return h, ocean, nb, necks


def keep_channels(
    h: np.ndarray,
    ocean: np.ndarray,
    px: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Maintain at least ``isl_channel_4m`` of sea between other islands and the
    main island by tapering encroaching tips down smoothly."""
    land = ~ocean
    s = 2
    land_s = land[::s, ::s]
    main = largest_component(land_s, conn8=True)
    other = land_s & ~main
    if not other.any():
        return h, ocean
    d = ndimage.distance_transform_edt(~main) * px * s
    w = P["isl_channel_4m"]
    near = other & (d < w + 450.0)
    if not near.any():
        return h, ocean
    # Keep default grid_mode=False here to match historical 4 m channel tapering.
    dd = ndimage.zoom(d, s, order=1)[:h.shape[0], :h.shape[1]]
    dd = np.pad(dd, ((0, h.shape[0] - dd.shape[0]), (0, h.shape[1] - dd.shape[1])), mode="edge")
    nr = ndimage.zoom(near.astype(np.float32), s, order=0)[:h.shape[0], :h.shape[1]]
    nr = np.pad(nr, ((0, h.shape[0] - nr.shape[0]), (0, h.shape[1] - nr.shape[1])), mode="edge") > 0.5
    cap = np.where(dd < w, -1.0 - 0.03 * (w - dd), 0.06 * (dd - w))
    red = np.maximum(h - cap, 0.0) * np.where(dd < w, 1.0, smoothstep(w + 450.0, w + 120.0, dd))
    out = np.where(nr & land, h - red, h)
    oc = _main_water(out < 0)
    return np.where((out < 0) & ~oc, 0.3, out), oc


def _islet_apron(
    hw: np.ndarray,
    mw: np.ndarray,
    dw: np.ndarray,
    labw: np.ndarray,
    k: int,
    org: tuple[int, int, int],
    px: float,
    P: Mapping[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Grow a cuspate leeward beach-ridge apron from a narrow island over the
    shallowest nearby sea, clear of other land and map edges."""
    y0, x0, n = org
    ny, nx = hw.shape
    cy, cx = np.unravel_index(int(np.argmax(dw)), dw.shape)
    other = (labw > 0) & (labw != k)
    d_other = ndimage.distance_transform_edt(~other) * px if other.any() else np.full(hw.shape, 1e9)
    Yi, Xi = np.mgrid[0:ny, 0:nx]
    e_map = _edge_dist(Xi + x0, Yi + y0, n - 1) * px
    best: tuple[float, float, int, int] | None = None
    for th in np.linspace(0, 2 * math.pi, 24, endpoint=False):
        uy, ux = math.sin(th), math.cos(th)
        r = np.arange(0.0, 900.0, px)
        yy = np.clip(np.round(cy + uy * r / px).astype(int), 0, ny - 1)
        xx = np.clip(np.round(cx + ux * r / px).astype(int), 0, nx - 1)
        sea = ~mw[yy, xx] & (hw[yy, xx] < 0)
        if not sea.any():
            continue
        i0 = int(np.argmax(sea))
        seg = slice(i0, min(i0 + int(320.0 / px), r.size))
        if (d_other[yy[seg], xx[seg]] < P["pad_apron_gap"]).any() or (
            e_map[yy[seg], xx[seg]] < P["isl_edge_keep"] + 250.0
        ).any():
            continue
        depth = float(np.mean(hw[yy[seg], xx[seg]]))
        if best is None or depth > best[0]:
            best = (depth, th, int(yy[i0]), int(xx[i0]))
    if best is None:
        return hw, mw
    _, th, sy, sx = best
    uy, ux = math.sin(th), math.cos(th)
    ay, ax = sy + uy * 70.0 / px, sx + ux * 70.0 / px
    u = ((Yi - ay) * uy + (Xi - ax) * ux) * px
    v = (-(Yi - ay) * ux + (Xi - ax) * uy) * px
    pn = spectral_noise(max(ny, nx), rng, beta=2.5, lmax=250 / px, lmin=40 / px)[:ny, :nx]
    dn = spectral_noise(max(ny, nx), rng, beta=2.2, lmax=120 / px, lmin=24 / px)[:ny, :nx]
    un = np.clip(u / P["pad_apron_w"], 0.0, 1.0)
    e = np.maximum(np.abs(v) / (P["pad_apron_l"] * (1.0 - 0.65 * un)), np.abs(u) / P["pad_apron_w"]) + 0.1 * pn
    z = np.where(
        e < 1.0,
        2.0 + 2.5 * (1.0 - e * e) + 1.2 * np.clip(dn, -1.0, 1.5) * (1.0 - e),
        2.0 - 25.0 * (e - 1.0),
    )
    ok = (d_other >= P["pad_apron_gap"]) & (e_map >= P["isl_edge_keep"] + 50.0)
    hw = np.where(ok & (z > hw), z, hw)
    lab2, _ = ndimage.label(hw >= 0, structure=np.ones((3, 3)))
    mw = np.isin(lab2, np.unique(lab2[mw])) & (lab2 > 0)
    return hw, mw


def islet_pads(
    h: np.ndarray,
    ocean: np.ndarray,
    exclude: np.ndarray | None,
    px: float,
    P: Mapping[str, Any],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Ensure every satellite island >= ``pad_min_area`` has a buildable coastal
    site (natural flat, leeward apron, or contour-following marine bench)."""
    out = h.copy()
    land = ~ocean
    lab, nl = ndimage.label(land, structure=np.ones((3, 3)))
    if nl < 2:
        return out, []
    sizes = np.bincount(lab.ravel())[1:]
    main = int(np.argmax(sizes)) + 1
    rng = _rng(seed, 0x9AD)
    sub = 4
    pads: list[dict[str, Any]] = []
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
            hw, mw = _islet_apron(hw, mw, dw, lab[y0:y1, x0:x1], k, (y0, x0, h.shape[0]), px, P, rng)
            out[y0:y1, x0:x1] = hw
            dw = ndimage.distance_transform_edt(mw) * px
        skip, apron_done = False, False
        Rp = P["pad_r"]
        shore = P["pad_shore"]
        z_need = 0.5
        ok = np.zeros((1, 1), bool)
        cost = np.zeros((1, 1))
        ms = np.zeros((1, 1), bool)
        for _ in range(2):
            Rp = P["pad_r"]
            shore = P["pad_shore"]
            if apron_done:
                Rp, shore = P["pad_r_min"] + 20.0, P["pad_shore_min"]
            if dw.max() < Rp + shore:
                shore = max(P["pad_shore_min"], min(shore, float(dw.max()) - P["pad_r_min"]))
                Rp = min(Rp, float(dw.max()) - shore)
                if Rp < P["pad_r_min"]:
                    skip = True
                    break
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
            sl150 = ndimage.convolve(np.where(ms, sls, 0.0), disc150, mode="constant") / np.maximum(
                ndimage.convolve(msf, disc150, mode="constant"), 1.0
            )
            z_need = P["pad_z_min"] if float(hs[ms].max()) >= 3.0 * P["pad_z_min"] else 0.5
            ok = ms & (ds >= 150.0 + shore) & (mean >= z_need)
            if ok.any() and float(np.where(ok, sl150, np.inf).min()) <= P["pad_ok"]:
                j = int(np.argmin(np.where(ok, sl150, np.inf)))
                cy, cx = divmod(j, ms.shape[1])
                pads.append(
                    dict(y=(cy * sub + y0), x=(cx * sub + x0), r=150.0, z=float(hs[cy, cx]), km2=area / 1e6, built=False)
                )
                skip = True
                break
            ok = ms & (ds >= Rp + shore)
            if not ok.any():
                Rp = min(Rp, float(ds[ms].max()) - shore)
                ok = ms & (ds >= Rp + shore - 1e-6)
                if Rp < P["pad_r_min"] or not ok.any():
                    skip = True
                    break
            kr2 = int((Rp + 100.0) / (px * sub))
            yy2, xx2 = np.mgrid[-kr2:kr2 + 1, -kr2:kr2 + 1]
            knob = ndimage.maximum_filter(np.where(ms, hs, 0.0), footprint=np.hypot(yy2, xx2) <= kr2) - mean
            kr3 = int((Rp + 220.0) / (px * sub))
            yy3, xx3 = np.mgrid[-kr3:kr3 + 1, -kr3:kr3 + 1]
            ring = ((np.hypot(yy3, xx3) <= kr3) & (np.hypot(yy3, xx3) > kr + 2)).astype(np.float64)
            ring_mean = ndimage.convolve(np.where(ms, hs, 0.0), ring, mode="constant") / ring.sum()
            sea_ring = ndimage.convolve((~ms).astype(np.float64), ring, mode="constant", cval=1.0) / ring.sum()
            cost = (
                sd
                + 0.05 * mean
                + 20.0 * sl150
                + 0.4 * knob
                + 2.0 * np.maximum(ring_mean - mean, 0.0)
                + 0.3 * np.maximum(z_need - mean, 0.0)
                + 80.0 * np.maximum(0.25 - sea_ring, 0.0)
            )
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
        pn_ = spectral_noise(max(hw.shape), rng, beta=2.4, lmax=220 / px, lmin=40 / px)[:hw.shape[0], :hw.shape[1]]
        lob = (
            0.35 * (0.5 + 0.5 * np.cos(2 * th + rng.uniform(0, 2 * math.pi)))
            + 0.22 * (0.5 + 0.5 * np.cos(3 * th + rng.uniform(0, 2 * math.pi)))
            + 0.12 * (0.5 + 0.5 * np.cos(5 * th + rng.uniform(0, 2 * math.pi)))
            + 0.18 * np.clip(pn_ + 0.5, 0.0, None)
        )
        gdy, gdx = np.gradient(ndimage.gaussian_filter(dw, 60.0 / px))
        gl = math.hypot(float(gdy[cy, cx]), float(gdx[cy, cx]))
        uy, ux = (float(gdy[cy, cx]) / gl, float(gdx[cy, cx]) / gl) if gl > 1e-6 else (1.0, 0.0)
        del gdy, gdx
        d_e = np.hypot((-dy * ux + dx * uy) / P["pad_along"], (dy * uy + dx * ux) / P["pad_across"])
        de = d_e / (1.0 + lob)
        z_hi = P["pad_ramp"] * (dwc - Rp) + 1.0
        z_lo = min(z_need, z_hi) if z_need > 1.0 else 2.0
        z_p = float(np.clip(np.median(hw[mw & (d <= Rp)]), z_lo, max(z_hi, z_lo)))
        inner = mw & ((d_e <= 0.9 * Rp) | ((de <= Rp) & (hw <= z_p + P["pad_spread_h"])))
        sw = spectral_noise(max(hw.shape), rng, beta=2.5, lmax=200 / px, lmin=40 / px)[:hw.shape[0], :hw.shape[1]]
        surf = z_p + P["pad_tilt"] * (dw - dwc) + 0.25 * sw
        ext = mw & (d <= 1.8 * Rp) & (hw <= surf + P["pad_spread_h"]) & (dw >= shore)
        lab_e, _ = ndimage.label(ext | inner)
        reg = np.isin(lab_e, np.unique(lab_e[inner])) & (lab_e > 0)
        reg = (ndimage.gaussian_filter(reg.astype(np.float64), 30.0 / px) > 0.5) | inner
        cut_l = ndimage.gaussian_filter(np.maximum(hw - surf, 0.0), 6.0)
        blend = np.maximum(P["pad_blend"], 3.0 * cut_l)
        en = spectral_noise(max(hw.shape), rng, beta=2.6, lmax=260 / px, lmin=30 / px)[:hw.shape[0], :hw.shape[1]]
        t = np.clip(
            ndimage.distance_transform_edt(~reg) * px / (blend * np.clip(1.0 + 0.55 * en, 0.35, 1.9)),
            0.0,
            1.0,
        )
        t = np.where(reg, 0.0, ndimage.gaussian_filter(t, 4.0))
        w0 = np.where(hw < surf, t, t * t * (3.0 - 2.0 * t))
        relief = hw - ndimage.gaussian_filter(hw, 10.0)
        disc = np.hypot(Y - cy, X - cx) * px <= 150.0
        new = hw
        for keep in (P["pad_keep"], 0.5 * P["pad_keep"], 0.2 * P["pad_keep"], 0.0):
            w = keep + (1.0 - keep) * w0
            new = surf + (hw - surf) * w + 0.7 * relief * (1.0 - w) * np.sqrt(t) * (hw > surf)
            new = np.minimum(new, np.maximum(hw, 0.4 + P["pad_beach"] * dw))
            new = np.where(mw, np.maximum(new, np.minimum(hw, 0.4)), hw)
            gy, gx = np.gradient(new, px)
            if float(ndimage.uniform_filter(np.hypot(gx, gy), 5)[disc & mw].mean()) <= P["pad_slope"]:
                break
        out[y0:y1, x0:x1] = new
        pads.append(dict(y=cy + y0, x=cx + x0, r=Rp, z=z_p, km2=area / 1e6, built=True))
    return out, pads


def karst_bay(
    ocean: np.ndarray,
    vfoot: np.ndarray,
    sites: list[tuple[int, int]],
    shel: np.ndarray,
    px: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray | None, tuple[float, float] | None]:
    """Zone (0..1, 4 m) for sea karst islets in the most sheltered bay 300-1300 m
    from shore, clear of harbours, volcano, and map edges."""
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
    edge = _edge_dist(xx, yy, side)
    sc = np.where(oc16 & far & ~vnear & (d16 > 300.0) & (d16 < 1300.0) & (edge > 1500.0), shel, 0.0)
    sc = ndimage.gaussian_filter(sc, 6.0)
    if sc.max() < 0.2:
        return None, None
    j = int(np.argmax(sc))
    ky, kx = divmod(j, oc16.shape[1])
    zc = (
        oc16
        & (np.hypot(yy - ky * pc, xx - kx * pc) < P["isl_karst_r"])
        & (d16 > 150.0)
        & (edge > P["isl_edge_keep"] + 200.0)
    ).astype(np.float32)
    z16 = ndimage.gaussian_filter(zc, 3.0)
    f = ndimage.zoom(z16, s, order=1, grid_mode=True, mode="nearest")[:n, :n]
    f = np.pad(f, ((0, n - f.shape[0]), (0, n - f.shape[1])), mode="edge")
    return np.clip(f, 0.0, 1.0).astype(np.float32), (kx * pc, ky * pc)


def hong_island(
    h: np.ndarray,
    ocean: np.ndarray,
    cx: float,
    cy: float,
    rng: np.random.Generator,
    P: Mapping[str, Any],
    room: float = 1e9,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a limestone lagoon island ('hong': Koh Hong, El Nido Big Lagoon)
    with sheer karst walls, a shallow enclosed lagoon opening through one gap,
    and a sandy terrace on the opposite side. Returns ``(heights, foot)``."""
    del ocean
    n = h.shape[0]
    px = PX_FINE
    R = min(
        rng.uniform(2.0 * P["isl_hong_r_min"], 2.0 * P["isl_hong_r_max"]),
        max(room - P["isl_hong_terrace"] - P["isl_hong_channel"], room - P["isl_hong_site"] - P["isl_hong_channel"]),
    )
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

    def harm(amp: float, kmax: int) -> np.ndarray:
        f = np.zeros_like(th)
        for kk in range(2, kmax):
            f += rng.normal(0, amp / kk ** 0.5) * np.cos(kk * th + rng.uniform(0, 2 * math.pi))
        return f

    nz = spectral_noise(k, rng, beta=2.5, lmax=400 / px, lmin=60 / px)[:ny, :nx]
    hr = harm(rng.uniform(0.15, 0.35), 8)
    island = ndimage.binary_fill_holes(r / (R * (1.0 + hr)) + 0.08 * nz < 1.0)
    # Off-centre lagoon on the island's thin side.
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
    lagoon &= ndimage.binary_erosion(island, iterations=int(50.0 / px))
    # Slightly winding sea gap out through the thin wall.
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
    # Sandy terrace opposite the gap (room for a settlement/resort).
    tt_ = tl + math.pi + rng.uniform(-0.6, 0.6)
    tn = spectral_noise(k, rng, beta=2.6, lmax=400 / px, lmin=60 / px)[:ny, :nx]
    wt_max = min(P["isl_hong_terrace"], max(room - R - P["isl_hong_channel"], 120.0))
    wt = (
        wt_max
        * np.clip(1.6 * np.cos((th - tt_ + math.pi) % (2 * math.pi) - math.pi) - 0.3, 0.0, 1.0)
        * np.clip(1.0 + 0.12 * tn, 0.75, 1.25)
    )
    r_ext = R * (1.0 + hr) + wt
    terrace = (r < r_ext) & ~island & (wt > 20.0)
    # Pinnacle massif with sheer walls rising from every water edge.
    H = rng.uniform(P["isl_hong_h_min"], P["isl_hong_h_max"])
    top = 0.5 * H * (1.0 + 0.25 * spectral_noise(k, rng, beta=2.5, lmax=300 / px, lmin=50 / px)[:ny, :nx])
    ys, xs = np.nonzero(rock)
    for _ in range(int(rng.integers(10, 22))):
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
    out = np.where(lagoon, floor, out)
    out = np.where(gap, np.maximum(np.minimum(win, floor - 0.5), floor - 2.5), out)
    hn = h.copy()
    hn[y0:y1, x0:x1] = out
    foot = np.zeros(h.shape, bool)
    foot[y0:y1, x0:x1] = island | terrace
    return hn, foot


def coral_cays(
    h: np.ndarray,
    ocean: np.ndarray,
    rng: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Place ``isl_cays`` low sand islands with optional curving spits on open-water
    reef platforms. Returns ``(heights, sites_xy_m)``."""
    n = h.shape[0]
    px = PX_FINE
    s = 8
    oc = ocean[::s, ::s]
    d = ndimage.distance_transform_edt(oc) * px * s
    side = (n - 1) * px
    yy, xx = np.mgrid[0:oc.shape[0], 0:oc.shape[1]] * px * s
    edge = _edge_dist(xx, yy, side)
    ok = oc & (d > P["isl_cay_d_min"]) & (d < P["isl_cay_d_max"]) & (edge > P["isl_edge_keep"] + 700.0)
    sites: list[tuple[float, float]] = []
    for _ in range(int(P["isl_cays"])):
        cand = np.flatnonzero(ok.ravel())
        if cand.size == 0:
            break
        j = cand[rng.integers(cand.size)]
        cy, cx = divmod(j, oc.shape[1])
        cxm, cym = cx * px * s, cy * px * s
        sites.append((cxm, cym))
        ok &= np.hypot(xx - cxm, yy - cym) > 2500.0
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
        u = X * math.cos(ang) + Y * math.sin(ang)
        v = -X * math.sin(ang) + Y * math.cos(ang)
        th = np.arctan2(v, u)
        m = max(Y.shape)
        pn = spectral_noise(m, rng, beta=2.6, lmax=500 / px, lmin=60 / px)[:Y.shape[0], :Y.shape[1]]
        wob = 1.0 + 0.12 * np.cos(2 * th + rng.uniform(0, 6.3)) + 0.08 * np.cos(3 * th + rng.uniform(0, 6.3))
        e = np.hypot(u / a, v / b) / wob + 0.12 * pn
        win = h[y0:y1, x0:x1]
        plat = -(0.4 + 1.2 * smoothstep(0.0, 0.85, e)) + 0.25 * pn
        wplat = smoothstep(1.15, 0.95, e)
        out = np.where(wplat > 0, np.maximum(win, win + wplat * (plat - win)), win)
        side_ = 1 if rng.random() < 0.5 else -1
        for _ in range(int(rng.choice([1, 1, 2, 3]))):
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
                L = rng.uniform(1.5, 3.5) * ca
                sgn = 1 if rng.random() < 0.5 else -1
                su = sgn * uu - 0.6 * ca
                kb = rng.uniform(-0.25, 0.25)
                kb = math.copysign(0.25 + abs(kb), kb)
                bend = kb * su ** 2 / max(L, 1.0)
                ws = np.maximum(0.35 * cb * (0.65 + 0.35 * np.clip(1.0 - su / L, 0.0, 1.0)), 14.0)
                bend_l = kb * L
                dl = np.where(su > L, np.hypot(su - L, vv - bend_l), np.abs(vv - bend))
                spit = (
                    0.9
                    * np.clip(1.0 - (dl / ws) ** 2, 0.0, 1.0)
                    * (su > -0.6 * ca)
                    * smoothstep(0.95, 0.75, e)
                )
                cay = np.maximum(cay, spit)
            out = np.where(cay > 0.0, np.maximum(out, cay), out)
        hn = h.copy()
        hn[y0:y1, x0:x1] = out
        h = hn
    return h, sites
