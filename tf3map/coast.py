"""Coast-forming stages: the post-glacial sea-level rise that drowns the
lower valleys into rias and estuaries, and the delta that sediment builds
where the main river enters its drowned valley.

South China analogue: the Pearl and Han River deltas filled drowned bays in
the last ~7000 years. Hills that were islands in those bays now stand out of
a flat deltaic plain, and the unfilled valleys along the coast stay as rias
with steep island-studded shores (Hong Kong, Xiamen).
"""

import numpy as np
from numba import njit
from scipy import ndimage

from . import xp
from .kernels import DD, DX, DY, _pop, _push, priority_flood
from .common import UPSAMPLE as UPS_C
from .noise import smoothstep, spectral_noise


def fp_profile(s, L_w, P, z0=None):
    """Graded floodplain height (m) at distance s (m) from the mouth. Over
    the wet reach (where the bed is cut below the 0 m water plane) it rises
    fp_grad m/m plus a concave-up fp_rise m, so the banks grow higher
    upstream: with one flat water plane, an entrenched upper course stands
    in for a river that climbs. Beyond the wet reach it keeps rising at its
    gradient there (at least 3 fp_grad)."""
    z0 = P["fp_mouth"] if z0 is None else z0
    e = P.get("fp_rise_exp", 2.0)
    q = P.get("fp_rise", 0.0)
    sw = np.clip(s, 0.0, L_w)
    g_head = P["fp_grad"] + e * q / L_w
    return z0 + P["fp_grad"] * sw + q * (sw / L_w) ** e + max(3 * P["fp_grad"], g_head) * np.maximum(s - L_w, 0.0)


def finish_river(r, P, z_mouth=None):
    """(Re)compute a river's wet reach, pinned reach and graded floodplain
    profile (`fp_profile`) from its path, e.g. after a delta has extended
    it."""
    s = r["s"]
    z0 = P["delta_z_front"] if z_mouth is None else z_mouth
    L_w = min(P["river_wet_frac"] * s[-1], P["river_wet_max"])
    L_pin = min(L_w + P["river_pin_extra"], s[-1])
    return dict(r, L_w=L_w, L_pin=L_pin, z_fp=fp_profile(s, L_w, P, z0))


def open_diagonals(ocean):
    """Flood one land cell wherever two sea cells touch only at a corner,
    so every arm of the sea is 4-connected. Interpolation closes corner-only
    links, which would cut narrow rias off at game resolution."""
    ocean = ocean.copy()
    for _ in range(50):
        a = ocean[:-1, :-1]
        b = ocean[:-1, 1:]
        c = ocean[1:, :-1]
        d = ocean[1:, 1:]
        d1 = a & d & ~b & ~c          # sea on the main diagonal only
        d2 = b & c & ~a & ~d          # sea on the anti-diagonal only
        if not (d1.any() or d2.any()):
            break
        ocean[:-1, 1:] |= d1          # flood the upper-right cell of the block
        ocean[:-1, :-1] |= d2         # flood the upper-left cell of the block
    return ocean


@xp.stage
def sea_from_contour(h, min_island=0.01e6, px=4.0):
    """The sea at game resolution: everything below 0 m connected to the
    largest water body. Land specks smaller than min_island (m^2) are sunk.
    Returns the (possibly modified) heights and the sea mask."""
    X = xp.np
    hd = xp.dev(h)
    water = hd < 0
    lab, n = xp.label(water)
    if n == 0:
        return h, xp.host(water)
    ocean = lab == (int(X.argmax(xp.label_sizes(lab, n))) + 1)
    lab, n = xp.label(~ocean)
    small = X.concatenate([X.zeros(1, bool), xp.label_sizes(lab, n) < min_island / px ** 2])
    specks = small[lab]
    if specks.any():
        hd = X.where(specks, X.minimum(hd, -0.5), hd)
        ocean |= specks
    return xp.host(hd), xp.host(ocean)


def transgress(h, ocean_p, sea_frac, P):
    """Raise sea level until `sea_frac` of the map is under water. Uses the
    depression-filled surface, so every flooded cell is connected to the open
    sea (each cell drains monotonically to it). Returns new heights (sea
    level 0), the new sea mask and the rise in metres."""
    nc = h.shape[0]
    hf, _, _ = priority_flood(h.ravel(), ocean_p.ravel(), nc, nc, 1e-4)
    hf = hf.reshape(h.shape)
    rise = float(np.clip(np.quantile(hf, sea_frac), P["slr_min"], P["slr_max"]))
    ocean = hf < rise
    out = np.where(ocean, h, hf) - rise
    return out, ocean, rise


@njit(cache=True)
def sea_geodesic(ocean, depth, seeds, dx, depth_scale):
    """Distance (m) from the seed cells through sea cells only, with shallow
    water cheaper to cross: cost per metre = 1 + depth / depth_scale."""
    ny, nx = ocean.shape
    N = ny * nx
    dist = np.full(N, np.inf)
    hk = np.empty(8 * N + 8)
    hi = np.empty(8 * N + 8, np.int64)
    size = 0
    for c in seeds:
        dist[c] = 0.0
        size = _push(hk, hi, size, 0.0, c)
    while size > 0:
        key, c, size = _pop(hk, hi, size)
        if key > dist[c]:
            continue
        y = c // nx
        x = c - y * nx
        for k in range(8):
            yy = y + DY[k]
            xx = x + DX[k]
            if yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                continue
            if not ocean[yy, xx]:
                continue
            n = yy * nx + xx
            nd = key + DD[k] * dx * (1.0 + depth[yy, xx] / depth_scale)
            if nd < dist[n]:
                dist[n] = nd
                size = _push(hk, hi, size, nd, n)
    return dist.reshape(ny, nx)


def build_delta(h, ocean, river, rng, dxc, P):
    """Fill the drowned valley and bay in front of a river mouth with a flat
    deltaic plain. The plain is the set of sea cells within delta_len
    (noise-perturbed, so the front is lobate) of the mouth, measured through
    the water, and shallower than delta_depth. Its surface falls from
    fp_mouth at the old mouth to delta_z_front at the front. Returns the new
    heights, sea mask and the delta mask; re-route the drainage afterwards,
    since rivers now cross the plain to its front."""
    nc = h.shape[0]
    head = int(river["ys"][0]) * nc + int(river["xs"][0])
    depth = np.where(ocean, -h, 0.0)
    # seed the distance field from the sea cells next to the river mouth
    hy, hx = divmod(head, nc)
    seeds = [(hy + dy) * nc + (hx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
             if 0 <= hy + dy < nc and 0 <= hx + dx < nc and ocean[hy + dy, hx + dx]]
    if not seeds:
        return h, ocean, np.zeros_like(ocean)
    g = sea_geodesic(ocean, depth, np.array(seeds, np.int64), dxc, 10.0)
    L = P["delta_len"] * (1.0 + 0.3 * spectral_noise(nc, rng, beta=2.5, lmax=3000 / dxc, lmin=300 / dxc))
    delta = ocean & (g < L) & (depth < P["delta_depth"])
    # keep the part connected to the mouth (a narrow ria counts); close
    # small gaps but don't open, which would cut narrow inlets
    delta = ndimage.binary_closing(delta, iterations=2) & ocean
    lab, n = ndimage.label(delta, structure=np.ones((3, 3)))
    near = [lab[s // nc, s % nc] for s in seeds if lab[s // nc, s % nc] > 0]
    if not near:
        return h, ocean, np.zeros_like(ocean)
    delta = np.isin(lab, near)
    t = np.clip(g / np.maximum(L, 1.0), 0.0, 1.0)
    z = P["fp_mouth"] + (P["delta_z_front"] - P["fp_mouth"]) * t
    h = np.where(delta, z, h)
    ocean = ocean & ~delta
    # bays the delta has closed off from the open sea silt up as well (water
    # must stay one connected sea for ships)
    lab, n = ndimage.label(ocean, structure=np.ones((3, 3)))
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        cut = ocean & (lab != int(np.argmax(sizes)) + 1)
        h = np.where(cut, P["delta_z_front"], h)
        ocean &= ~cut
        delta |= cut

    # The river's course across the new plain: the shortest way from the old
    # mouth to the open sea, cut a little below the plain and falling all
    # the way, so the drainage follows it straight to the delta front
    # instead of wandering round the old bay's outline.
    dseeds = [c for c in [(hy + dy) * nc + (hx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
              if 0 <= c < nc * nc and delta.ravel()[c]]
    front = delta & ndimage.binary_dilation(ocean, structure=np.ones((3, 3)))
    if dseeds and front.any():
        g2 = sea_geodesic(delta, np.zeros(delta.shape), np.array(dseeds, np.int64), dxc, 1.0)
        gf = np.where(front, g2, np.inf)
        k = int(np.argmin(gf))
        if np.isfinite(gf.flat[k]):
            path = []
            py, px = divmod(k, nc)
            for _ in range(4 * nc):
                path.append((py, px))
                best = (g2[py, px], py, px)
                for ddy in (-1, 0, 1):
                    for ddx in (-1, 0, 1):
                        qy, qx = py + ddy, px + ddx
                        if 0 <= qy < nc and 0 <= qx < nc and g2[qy, qx] < best[0]:
                            best = (g2[qy, qx], qy, qx)
                if best[1:] == (py, px):
                    break
                py, px = best[1], best[2]
            path = path[::-1]                          # from the old mouth to the front
            K = max(len(path) - 1, 1)
            for i, (py, px) in enumerate(path):
                z_p = P["fp_mouth"] - 0.2 - (P["fp_mouth"] - P["delta_z_front"] + 0.1) * i / K
                h[py, px] = min(h[py, px], z_p)
    return h, ocean, delta


def _shelter(land, r_cells, n_dir=16):
    """Share of directions in which land lies within r_cells (map edges
    count as open sea). On the active backend."""
    X = xp.np
    ny, nx = land.shape
    pad = r_cells + 1
    L = X.pad(xp.dev(land), pad, constant_values=False)
    hits = X.zeros((ny, nx), np.int32)
    for k in range(n_dir):
        a = 2 * np.pi * k / n_dir
        hit = X.zeros((ny, nx), bool)
        for t in range(2, r_cells + 1, 2):
            dy = int(round(t * np.sin(a)))
            dx = int(round(t * np.cos(a)))
            hit |= L[pad + dy:pad + dy + ny, pad + dx:pad + dx + nx]
        hits += hit
    return hits / n_dir


@xp.stage
def seabed(h, ocean, rivers, px, P):
    """Natural sea floor of a silty South China coast: shallow everywhere,
    a little deeper off rocky shores, shallow bars off river mouths (the
    shelf is shallow where the channels end). Natural deep-water harbours
    are rare: up to n_harbours sheltered bays among rocky headlands get a
    natural deep with a broad trough out to open water. Returns new heights and
    the harbour sites (x, y in fine pixels)."""
    X = xp.np
    n = h.shape[0]
    ocean_d = xp.dev(ocean)
    hd = xp.dev(h)
    d, (iy, ix) = xp.edt(ocean_d, return_indices=True)
    d *= px
    land = ~ocean_d
    gy, gx = X.gradient(xp.gaussian_filter(X.where(land, hd, 0.0), 40.0 / px), px)
    rock = smoothstep(0.08, 0.35, X.hypot(gx, gy)[iy, ix])
    del iy, ix, gy, gx
    depth = (P["shelf_z0"] + P["shelf_near"] * (1.0 - X.exp(-d / P["shelf_near_len"]))
             + P["shelf_far"] * (1.0 - X.exp(-d / P["shelf_far_len"]))
             + P["shelf_rock"] * rock * (1.0 - X.exp(-d / 60.0)))
    out = X.where(ocean_d, -depth, hd)

    # deep-water harbours, chosen on a 16 m grid
    s = 4
    oc = ocean[::s, ::s]
    dc = xp.host(d[::s, ::s])
    rk = xp.host(rock[::s, ::s])
    shel = xp.host(_shelter(~oc, int(2500.0 / (px * s))))
    score = np.where(oc & (dc > 30.0) & (dc < 500.0), shel * (0.4 + 0.6 * rk), 0.0)
    yy, xx = np.mgrid[0:oc.shape[0], 0:oc.shape[1]]
    for r in rivers:                                   # not in front of river mouths
        my, mx = r["ys"][0] * UPS_C, r["xs"][0] * UPS_C
        score[np.hypot(yy * s - my, xx * s - mx) * px < 2500.0] = 0.0
    sites = []
    for i in range(P["n_harbours"]):
        j = int(np.argmax(score))
        # the best site is always taken (every map gets one deep harbour);
        # further ones only if they are genuinely sheltered
        if score.flat[j] < (0.1 if i == 0 else P["harbour_min_shelter"]):
            break
        cy, cx = divmod(j, oc.shape[1])
        sites.append((cx * s, cy * s))
        score[np.hypot(yy - cy, xx - cx) * px * s < 4000.0] = 0.0
    if not sites:
        return xp.host(out), sites
    # Each harbour is a natural deep: the floor sinks towards the middle of
    # the sheltered water (a bowl that follows its shores, deepest far from
    # them) and continues as a broad trough down the middle of the water to
    # where the open sea is as deep, widening as it goes: a scoured strait
    # or drowned valley, not a dredged pit and channel.
    H = P["harbour_depth"]
    R = P["harbour_radius"]
    base_c = xp.host(depth[::s, ::s])
    nyc, nxc = oc.shape
    mid = 3.0 * np.exp(-dc / 150.0)                    # near the shores is dear: keep to mid-water
    wgt = np.zeros(oc.shape)
    for cx, cy in sites:
        src = np.array([(cy // s) * nxc + cx // s], np.int64)
        g = sea_geodesic(oc, np.zeros(oc.shape), src, px * s, 1.0)
        wgt = np.maximum(wgt, np.where(np.isfinite(g), np.exp(-(g / R) ** 2), 0.0))
        gf = sea_geodesic(oc, mid, src, px * s, 1.0)
        deep = np.isfinite(gf) & (base_c > 0.9 * H)
        if not deep.any():
            continue
        k = int(np.argmin(np.where(deep, gf, np.inf)))
        py, pxx = divmod(k, nxc)
        path = [(py, pxx)]
        for _ in range(4 * nyc):                       # down the cost field to the harbour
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
        path = np.array(path[::-1])                    # from the harbour out
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))]) * px * s
        sig = P.get("harbour_trough_w", 220.0) + P.get("harbour_trough_widen", 0.15) * arc
        on = np.ones(oc.shape, bool)
        on[path[:, 0], path[:, 1]] = False
        dp, (jy, jx) = ndimage.distance_transform_edt(on, return_indices=True)
        amap = np.zeros(oc.shape)
        amap[path[:, 0], path[:, 1]] = sig
        wgt = np.maximum(wgt, np.where(oc, np.exp(-(dp * px * s / amap[jy, jx]) ** 2), 0.0))
    # onto the 4 m grid (bilinear), only deepening the natural floor
    w = ndimage.zoom(wgt, s, order=1, grid_mode=True, mode='nearest')[:n, :n]
    w = np.pad(w, ((0, n - w.shape[0]), (0, n - w.shape[1])), mode='edge')
    w = xp.dev(np.where(ocean, w, 0.0))
    deep_h = -H * (1.0 - X.exp(-d / P.get("harbour_shore_len", 80.0)))
    out = X.where(ocean_d, X.minimum(out, out + w * (deep_h - out)), out)
    return xp.host(out), sites
