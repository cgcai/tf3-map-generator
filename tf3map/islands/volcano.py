"""Optional stratovolcano geometry, placement, barrancos, lava flows, and craters."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import ndimage

from ..noise import smoothstep, spectral_noise


def volcano_spec(rng: np.random.Generator, P: Mapping[str, Any]) -> dict[str, Any]:
    """Random stratovolcano specification.

    The profile ``h = zb + (H0 - zb) (1 - r/Rb)^p`` (concave up: upper flank
    slope ``s_top = p (H0 - zb) / Rb``, flattening on the lower flanks) reaches
    depth ``zb`` at base radius ``Rb``; its apex ``H0`` is truncated by the
    summit crater, whose rim stands at ``H`` (``volc_h_*``). Around its toe
    (``r_toe``), a lava-fan apron of slope ``s_a`` runs ``W_a`` out to the
    coast at ``r_c`` (before lobes).
    """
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
    # Lava-fan apron (ring plain): gentle ramp from the cone's toe to the coast (Ternate, Bali).
    s_a = rng.uniform(P["volc_apron_s_min"], P["volc_apron_s_max"])
    W_a = rng.uniform(P["volc_apron_w_min"], P["volc_apron_w_max"])
    h_toe = s_a * W_a
    r_toe = Rb * (1.0 - ((h_toe - zb) / (H0 - zb)) ** (1.0 / p))
    r_c = r_toe + W_a
    k = np.arange(2, 10)
    lobe_a = rng.uniform(0.3, 1.0, k.size) / k ** 0.6
    lobe_a *= 0.5 * P["volc_lobe"] / np.sqrt((lobe_a ** 2).sum() / 2)
    v: dict[str, Any] = dict(
        H=H,
        H0=H0,
        p=p,
        s_top=s_top,
        zb=zb,
        Rb=Rb,
        r_c=r_c,
        s_a=s_a,
        W_a=W_a,
        r_toe=r_toe,
        lobe_k=k,
        lobe_a=lobe_a,
        lobe_ph=rng.uniform(0, 2 * math.pi, k.size),
        crater_r=rcr,
        crater_d=rng.uniform(P["volc_crater_d_min"], P["volc_crater_d_max"]),
        crater_tilt=rng.uniform(0, 2 * math.pi),
        seed=int(rng.integers(1 << 30)),
    )
    # Old lava fans reaching out as low headlands (bays between them) and crater breach azimuth.
    nf = int(rng.integers(5, 10))
    v["fans"] = [
        (rng.uniform(-math.pi, math.pi), rng.uniform(0.1, 0.3), rng.uniform(0.03, 0.1))
        for _ in range(nf)
    ]
    v["breach_th"] = rng.uniform(-math.pi, math.pi)
    return v


def _lobes(th: np.ndarray, v: Mapping[str, Any]) -> np.ndarray:
    """Azimuthal radius modulation from harmonic lobes and old lava fans."""
    out = np.zeros_like(th)
    for k, a, ph in zip(v["lobe_k"], v["lobe_a"], v["lobe_ph"]):
        out += a * np.cos(k * th + ph)
    for tf, wf, af in v.get("fans", ()):
        out += af * np.exp(-(((th - tf + math.pi) % (2 * math.pi) - math.pi) / wf) ** 2)
    return out


def volcano_disc(
    shape: tuple[int, int],
    v: Mapping[str, Any],
    dx: float,
    scale: float = 1.0,
) -> np.ndarray:
    """Bool mask (on a grid of spacing *dx*) of the volcano's land footprint."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    X, Y = xx * dx - v["cx"], yy * dx - v["cy"]
    r = np.hypot(X, Y)
    th = np.arctan2(Y, X)
    return r < v["r_c"] * scale * (1.0 + _lobes(th, v))


def place_volcano(
    v: Mapping[str, Any],
    hc: np.ndarray,
    ocean_c: np.ndarray,
    dxc: float,
    P: Mapping[str, Any],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Position the volcano against the post-infill coast so a separate cone
    faces the nearest island across ``v['strait']`` and a joined cone overlaps
    the main island by ``volc_overlap`` of its radius; sink crowded islets."""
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

    def gap_at(cx: float, cy: float) -> float:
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
    # Keep the coast clear of the map edges.
    r_out = v["r_c"] * (
        1.0
        + max(
            1.1 * float(np.abs(v["lobe_a"]).sum()),
            float(_lobes(np.linspace(-math.pi, math.pi, 721), v).max()),
        )
        + 3.0 * P["volc_coast_irr"]
    )
    lim = r_out + max(0.85 * P["isl_edge_margin"], P["isl_edge_keep"] + 50.0)
    cx = float(np.clip(v["cx"] + t * u[0], lim, side - lim))
    cy = float(np.clip(v["cy"] + t * u[1], lim, side - lim))
    v_out = dict(v, cx=cx, cy=cy)
    v_out["gap"] = gap_at(cx, cy)
    # Sink islets under or crowding the volcano.
    disc = volcano_disc(hc.shape, v_out, dxc, 1.0)
    crowd = ndimage.binary_dilation(disc, iterations=int(400.0 / dxc))
    for i in range(1, nl + 1):
        if i == main_id:
            continue
        m = lab == i
        if (m & crowd).any():
            hc = np.where(m, -5.0, hc)
            ocean_c = ocean_c | m
    return v_out, hc, ocean_c


def _polar_field(
    rng: np.random.Generator,
    Mt: int,
    Mr: int,
    sig_t: float,
    sig_r: float,
) -> np.ndarray:
    """Smooth Gaussian noise on a polar grid (``Mr`` radii x ``Mt`` angles),
    periodic around the circle, normalised to std 1."""
    w = rng.standard_normal((Mr, Mt))
    f = ndimage.gaussian_filter(w, (sig_r, sig_t), mode=("nearest", "wrap"))
    return f / (f.std() + 1e-12)


def _polar_sample(f: np.ndarray, r: np.ndarray, th: np.ndarray, dr: float) -> np.ndarray:
    """Sample a polar field bilinearly at ``(r, th)``, periodic in angle."""
    Mr, Mt = f.shape
    rows = np.clip(r / dr, 0.0, Mr - 1.001)
    cols = (th % (2 * math.pi)) / (2 * math.pi) * Mt
    fe = np.concatenate([f, f[:, :1]], axis=1)          # wrap column for interpolation
    return ndimage.map_coordinates(fe, [rows, cols], order=1, mode="nearest")


def _ring_noise(rng: np.random.Generator, Mt: int, sig: float) -> np.ndarray:
    """Smooth periodic noise around a circle (*Mt* samples, correlation *sig*), std 1."""
    f = ndimage.gaussian_filter1d(rng.standard_normal(Mt), sig, mode="wrap")
    return f / (f.std() + 1e-12)


def _ring_sample(f: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Linearly interpolate a periodic ring noise array at angles *th*."""
    Mt = f.size
    x = (th % (2 * math.pi)) / (2 * math.pi) * Mt
    return np.interp(x, np.arange(Mt + 1), np.concatenate([f, f[:1]]))


def _volcano_cone_surface(
    r: np.ndarray,
    th: np.ndarray,
    v: Mapping[str, Any],
    ny: int,
    nx: int,
    m: int,
    px: float,
    rng: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Base stratovolcano cone, ring-plain apron, coastal irregularity, and wandering toe."""
    H0, zb, p, Rb, rc = v["H0"], v["zb"], v["p"], v["Rb"], v["r_c"]
    # Lava-fan lobes on lower flanks and broad flank asymmetry all the way up.
    asym = np.zeros_like(th)
    for k in (1, 2, 3):
        asym += rng.normal(0.0, 0.05 / k) * np.cos(k * th + rng.uniform(0, 2 * math.pi))
    lob = _lobes(th, v) * smoothstep(0.25 * rc, 0.95 * rc, r) + asym * smoothstep(0.0, 0.3 * rc, r)
    # Irregular coast (lava headlands and coves at every scale); own RNG stream.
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
    # Apron: gentle ramp to the coast, steeper under water, smoothly joined at the toe.
    za = np.where(re < rc, v["s_a"] * (rc - re), -0.12 * (re - rc))
    ka = 22.0
    hk = np.clip(ka - np.abs(z0 - za), 0.0, None) / ka
    z0 = np.maximum(z0, za) + hk * hk * ka / 4.0
    del za, hk
    # Summit inside the crater rim: low dome (the crater is cut after fine incision).
    rcr = v["crater_r"]
    z0 = np.minimum(z0, v["H"] + 8.0 * np.clip(1.0 - (r / rcr) ** 2, 0.0, 1.0))
    slope0 = v["s_top"] * np.clip(1.0 - rho, 0.0, 1.0) ** (p - 1.0)
    rt = v["r_toe"]
    # Old lava lobes on the apron: broad, low swell (none at the shore).
    swell = spectral_noise(m, rng, beta=3.0, lmax=900 / px, lmin=180 / px)[:ny, :nx]
    z0 = z0 + 2.5 * swell * smoothstep(rt - 300.0, rt + 100.0, re) * (1.0 - smoothstep(rc - 350.0, rc - 120.0, re))
    # Cone toe (where barrancos die out) wanders azimuthally.
    rt_th = rt * (1.0 + 0.12 * _ring_sample(_ring_noise(rng, 720, 18.0), th))
    return re, rho, z0, slope0, rt_th


def _volcano_cones_and_flows(
    X: np.ndarray,
    Y: np.ndarray,
    r: np.ndarray,
    z0: np.ndarray,
    v: Mapping[str, Any],
    rng: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Place parasitic cinder cones and select vents for young lava flows."""
    rt = v["r_toe"]
    cones: list[dict[str, Any]] = []
    nco = int(rng.integers(P["volc_cones_min"], P["volc_cones_max"] + 1))
    for _ in range(30):
        if len(cones) >= nco:
            break
        rr = rng.uniform(0.35, 0.8) * rt
        ang = rng.uniform(0, 2 * math.pi)
        ccx, ccy = rr * math.cos(ang), rr * math.sin(ang)
        if any(math.hypot(ccx - c["x"], ccy - c["y"]) < 700.0 for c in cones):
            continue
        cones.append(
            dict(
                x=ccx,
                y=ccy,
                H=rng.uniform(P["volc_cone_h_min"], P["volc_cone_h_max"]),
                ang=ang,
                vent=False,
                kind="cinder",
            )
        )
    # Young lava flows, each from a cinder cone or a dedicated spatter cone.
    nfl = int(rng.integers(P["volc_flows_min"], P["volc_flows_max"] + 1))
    flows: list[dict[str, Any]] = []
    for _ in range(nfl):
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
            c = dict(
                x=rv * math.cos(th0),
                y=rv * math.sin(th0),
                H=rng.uniform(18.0, 35.0),
                ang=th0,
                vent=True,
                kind="spatter",
            )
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
        d = dd * (
            1.0
            + 0.1 * np.cos(2 * thc + rng.uniform(0, 6.3))
            + 0.07 * np.cos(3 * thc + rng.uniform(0, 6.3))
            + 0.04 * np.cos(5 * thc + rng.uniform(0, 6.3))
        )
        t = np.clip((Rc - d) / (Rc - c["r_rim"]), 0.0, 1.0)
        zc = Hc * (0.35 * t * t * (3.0 - 2.0 * t) + 0.65 * t)   # straight flanks, rounded foot and rim
        if not c["vent"]:
            # Older cone: a few gullies of varying depth on its flanks.
            gn = _ring_noise(rng, 512, 512 / (math.pi * rng.uniform(4, 7)))
            ga = 0.5 + 0.5 * np.tanh(_ring_sample(_ring_noise(rng, 512, 30.0), thc))
            gd = (
                0.16
                * Hc
                * ga
                * smoothstep(c["r_rim"], 1.5 * c["r_rim"], dd)
                * (1.0 - smoothstep(0.7 * Rc, Rc, dd))
            )
            zc = zc - gd * smoothstep(1.0, 0.3, np.abs(_ring_sample(gn, thc)) / 0.3) * (zc > 0)
        else:
            young = np.maximum(young, smoothstep(1.3 * Rc, 0.9 * Rc, dd))
        zc_all = np.where(zc > 0, np.maximum(zc_all, z0 + zc), zc_all)
    return np.maximum(z0, zc_all), young, cones, flows


def _volcano_barrancos(
    r: np.ndarray,
    re: np.ndarray,
    th: np.ndarray,
    z0: np.ndarray,
    slope0: np.ndarray,
    rt_th: np.ndarray,
    young: np.ndarray,
    Rext: float,
    v: Mapping[str, Any],
    rng: np.random.Generator,
    P: Mapping[str, Any],
) -> np.ndarray:
    """Three generations of radial barrancos plus the crater-breach valley."""
    rc, rt, rcr = v["r_c"], v["r_toe"], v["crater_r"]
    Mt, Mr = 2048, 320
    dr = Rext / (Mr - 1)
    sf = 0.3 + 0.7 * smoothstep(0.03, 0.3, slope0)
    # Barrancos shallow out across the apron and stop above the shore.
    fade = (0.08 + 0.92 * (1.0 - smoothstep(rt_th - 450.0, rt_th + 150.0, re))) * (
        1.0 - smoothstep(rc - 300.0, rc, re)
    )
    N0, D0, t0 = P["volc_gully_n"], P["volc_gully_d"], P["volc_gully_t"]
    depth = np.zeros_like(r)
    for N, D, h_lo, h_hi, lr in (
        (N0, D0, 1.05 * rcr, 0.35 * rt, 1.0),
        (2.3 * N0, 0.5 * D0, 0.25 * rt, 0.55 * rt, 0.7),
        (5.0 * N0, 0.25 * D0, 0.45 * rt, 0.75 * rt, 0.45),
    ):
        sig_t = Mt / (math.pi * N)
        f = _polar_field(rng, Mt, Mr, sig_t, lr * P["volc_gully_lr"] / dr)
        amp = _polar_field(rng, Mt, Mr, 2 * sig_t, 1.5 * P["volc_gully_lr"] / dr)
        wid = _polar_field(rng, Mt, Mr, sig_t, 0.6 * P["volc_gully_lr"] / dr)
        hd = _ring_noise(rng, Mt, 0.7 * sig_t)
        fs = _polar_sample(f, re, th, dr)
        nf = np.abs(fs)
        # Only zero lines crossed one way round avoid U-shaped trenches where blobs end.
        dth = 0.25 * sig_t * 2 * math.pi / Mt
        side = smoothstep(
            0.0,
            0.12,
            _polar_sample(f, re, th + dth, dr) - _polar_sample(f, re, th - dth, dr),
        )
        a = 0.75 + 0.35 * np.clip(_polar_sample(amp, re, th, dr), -1.5, 1.5)
        head = h_lo + (h_hi - h_lo) * (0.5 + 0.5 * np.tanh(1.2 * _ring_sample(hd, th)))
        tt = (
            t0
            * (1.0 + 0.6 * (1.0 - smoothstep(0.0, 0.6 * rt, re)))
            * np.clip(1.0 + 0.4 * _polar_sample(wid, re, th, dr), 0.4, 1.8)
        )
        on = smoothstep(head, head + 0.12 * rt, re)
        depth = np.maximum(depth, D * a * on * fade * sf * side * smoothstep(1.0, 0.3, nf / tt))
        del f, amp, wid, nf, a, fs, side
    # Crater breach continues as the deepest barranco, wandering slightly.
    wn = _ring_noise(rng, 512, 20.0)
    wob = 70.0 * np.interp(np.clip(re / Rext, 0, 1) * 511, np.arange(512), wn) / np.maximum(re, 60.0)
    s_b = re * np.abs((th - v["breach_th"] - wob + math.pi) % (2 * math.pi) - math.pi)
    wb = 0.3 * rcr + 0.05 * np.maximum(re - rcr, 0.0)
    Db = (
        0.9 * D0 * smoothstep(0.8 * rcr, 1.2 * rcr, re) * (1.0 - smoothstep(0.3 * rt, 0.7 * rt, re))
        + 0.5 * D0 * smoothstep(0.3 * rt, 0.7 * rt, re)
    ) * fade
    depth = np.maximum(depth, Db * np.clip(1.0 - s_b / wb, 0.0, 1.0) ** 1.3)
    # No channel reaches below the sea; young vents are not gullied.
    return depth * smoothstep(2.0, 14.0, z0) * (1.0 - young)


def _volcano_lava_flows(
    re: np.ndarray,
    th: np.ndarray,
    r: np.ndarray,
    z: np.ndarray,
    z0: np.ndarray,
    lump: np.ndarray,
    flows: list[dict[str, Any]],
    v: Mapping[str, Any],
    rng: np.random.Generator,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Drape young aa lava flows with levees and lobate deltas from their vents."""
    rc = v["r_c"]
    fl = np.zeros_like(r)
    for fd in flows:
        th0, c = fd["th"], fd["cone"]
        r0 = fd["r0"] + 0.4 * c["R"]
        r1 = rc * (1.0 + _lobes(np.array([th0]), v)[0]) + rng.uniform(150.0, 450.0)
        T = rng.uniform(P["volc_flow_t_min"], P["volc_flow_t_max"])
        w1 = rng.uniform(P["volc_flow_w_min"], P["volc_flow_w_max"])
        w0 = max(0.25 * w1, 0.6 * c["R"])
        # Axis wanders gently down the slope.
        kk = rng.uniform(2.0, 4.0)
        ph = rng.uniform(0, 2 * math.pi)
        wob = 0.35 * w1 * np.sin(kk * math.pi * (re - r0) / (r1 - r0) + ph) * smoothstep(r0, r0 + 400.0, re)
        dth = (th - th0 + math.pi) % (2 * math.pi) - math.pi
        s = np.abs(re * dth - wob)
        u = np.clip((re - r0) / (r1 - r0), 0.0, 1.2)
        w = w0 + (w1 - w0) * np.sqrt(np.clip(u, 0.0, 1.0))
        # Rounded, lobate front (elliptic cap) with levees along the margins.
        cap = 0.7 * w1
        q = np.sqrt((np.maximum(re - (r1 - cap), 0.0) / cap) ** 2 + (s / w) ** 2) * (1.0 + 0.1 * lump)
        q *= 1.0 + 0.12 * np.sin(5.0 * np.arctan2(s, np.maximum(re - (r1 - cap), 1e-3)) + ph)
        lat = smoothstep(1.0, 0.75, q) * (1.0 + 0.15 * np.exp(-((q - 0.82) / 0.07) ** 2))
        lon = smoothstep(r0 - 0.5 * c["R"], r0 + 200.0, re)     # out of the vent's breach
        thick = T * (0.6 + 0.4 * u) * lat * lon
        fl = np.maximum(fl, thick)
        fd.update(r1=r1, T=T, w=w1)
    # Aa lava: hummocky, rough surface burying older barrancos.
    z = np.where(fl > 0.05, np.maximum(z, z0 + fl * (1.0 + 0.08 * lump)), z)
    return z, fl


def build_volcano(
    h: np.ndarray,
    v: Mapping[str, Any],
    px: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Add the stratovolcano to the 4 m heights *h*; returns ``(heights, foot, info)``."""
    n = h.shape[0]
    rng = np.random.default_rng([v["seed"], 1])
    Rb, rc = v["Rb"], v["r_c"]
    # Window must hold the lobed, fanned coast so its edge never cuts straight shores.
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

    re, rho, z0, slope0, rt_th = _volcano_cone_surface(r, th, v, ny, nx, m, px, rng, P)
    zs, young, cones, flows = _volcano_cones_and_flows(X, Y, r, z0, v, rng, P)
    depth = _volcano_barrancos(r, re, th, z0, slope0, rt_th, young, Rext, v, rng, P)
    z = zs - depth
    # Roughness, stronger on the steep upper cone, none on the low apron (smooth coast).
    rough = spectral_noise(m, rng, beta=2.2, lmax=150 / px, lmin=12 / px)[:ny, :nx]
    z += (0.3 + 2.0 * slope0) * 0.5 * rough * (rho < 1.0) * smoothstep(4.0, 20.0, z0)
    lump = spectral_noise(m, rng, beta=2.5, lmax=200 / px, lmin=25 / px)[:ny, :nx]
    z, fl = _volcano_lava_flows(re, th, r, z, z0, lump, flows, v, rng, P)

    vz = np.where(rho < 1.0, z, -1e9)
    hb = h[y0:y1, x0:x1]
    k = 6.0
    hh = np.clip(k - np.abs(vz - hb), 0.0, None) / k
    out = h.copy()
    out[y0:y1, x0:x1] = np.maximum(hb, vz) + hh * hh * k / 4.0
    foot = np.zeros(h.shape, bool)
    foot[y0:y1, x0:x1] = (rho < 1.0) & (vz >= hb - 1.0) & ((re < rc + 60.0) | (fl > 1.0))
    info = dict(
        cones=[
            dict(
                x=c["x"] + v["cx"],
                y=c["y"] + v["cy"],
                H=c["H"],
                R=c["R"],
                r_rim=c["r_rim"],
                vent=c["vent"],
                breach=c.get("breach"),
                kind=c["kind"],
            )
            for c in cones
        ],
        flows=[dict(th=f_["th"], r1=f_["r1"], T=f_["T"], w=f_["w"]) for f_ in flows],
    )
    return out, foot, info


def volcano_craters(
    h: np.ndarray,
    v: Mapping[str, Any],
    info: Mapping[str, Any],
    px: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Cut the summit crater and cinder-cone craters into *h* (after fine incision).

    Returns ``(heights, keep)`` where *keep* marks closed crater hollows to preserve
    during land pit filling.
    """
    n = h.shape[0]
    rng = np.random.default_rng([v["seed"], 2])
    off = 0.15 * v["crater_r"]
    craters: list[tuple[float, float, float, float, float, float]] = [
        (
            v["cx"] + off * math.cos(v["crater_tilt"]),
            v["cy"] + off * math.sin(v["crater_tilt"]),
            v["crater_r"],
            v["crater_d"],
            v["breach_th"],
            0.3,
        )
    ]
    for c in info["cones"]:
        if c["kind"] == "spatter":
            craters.append((c["x"], c["y"], c["r_rim"], 0.35 * c["H"], c["breach"], 0.1))
        else:
            br = c["breach"] if c["vent"] else rng.uniform(-math.pi, math.pi)
            craters.append(
                (
                    c["x"],
                    c["y"],
                    c["r_rim"] * rng.uniform(0.85, 1.05),
                    0.3 * c["H"] * rng.uniform(0.8, 1.2),
                    br,
                    0.15 if c["vent"] else 0.6,
                )
            )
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
        # Rough walls and talus: blocky noise, strongest on the inner walls.
        m = max(win.shape)
        rough = spectral_noise(
            m, rng, beta=2.4, lmax=max(60.0, 0.4 * rcr) / px, lmin=8.0 / px
        )[:win.shape[0], :win.shape[1]]
        s_in = zf + D * np.clip((t - 0.45) / 0.55, 0.0, None) ** 1.7 + 0.06 * D * rough * smoothstep(0.2, 0.7, t)
        # Breach: notch down to bf * D opening into a slightly wandering V-shaped flank valley.
        db = (th - tb + math.pi) % (2 * math.pi) - math.pi
        along = dist * np.cos(db)
        lat = np.abs(dist * np.sin(db) + 0.15 * rcr * np.sin(along / (0.7 * rcr) + rng.uniform(0, 6.3)))
        wb = 0.06 * rcr + 0.05 * np.maximum(along - rcr, 0.0)
        zbr = zf + bf * D - 0.25 * np.maximum(along - 0.6 * rcr, 0.0)
        s_b = np.where(
            along > 0.3 * rcr,
            zbr + 1.0 * np.maximum(lat - wb, 0.0) * (1.0 + 0.25 * rough) + 0.04 * D * rough,
            np.inf,
        )
        cutz = np.minimum(s_in, s_b)
        # Rounded rim, not a sharp circle.
        kk = 0.12 * D
        hh = np.clip(kk - np.abs(win - cutz), 0.0, None) / kk
        new = np.minimum(win, cutz) - hh * hh * kk / 4.0
        keep[y0:y1, x0:x1] |= (new < win - 0.5) & (d < 1.3 * rcr)
        h[y0:y1, x0:x1] = new
    return h, keep
