#!/usr/bin/env python3
"""
tf3_terrain.py - out-of-band terrain generator for Transport Fever 3.

Produces a 16-bit grayscale PNG heightmap (4 m per pixel) for the TF3 Map
Editor's heightmap import, plus a hillshade preview and the import settings.

Pipeline
  1. Layout (coarse grid, 16 m/px): land/sea mask and a tectonic uplift field
     (coastal plains -> hill country -> mountain ranges) plus rock erodibility.
  2. Landscape evolution: implicit stream-power fluvial erosion with hillslope
     diffusion (Braun & Willett 2013 style). Valleys, drainage networks and
     ridgelines come from simulated erosion, not from noise.
  3. Upsample to game resolution (4 m/px) and add slope-scaled detail.
  4. Particle hydraulic erosion (gullies, sediment fans) and thermal/talus
     erosion at 4 m/px.
  5. TF3 water handling: water is ONE flat plane at 0 m, so the sea gets a
     shelf, coastlines are cleaned up, the lower courses of the big rivers are
     carved below 0 m so they hold water (tapering into dry stream beds
     upstream), and stray below-zero pits are filled.
  6. Export: 16-bit PNG, JSON with import settings, preview PNGs.

Usage
  python3 tf3_terrain.py --seed 7 --size 4097 --out out/mymap

Map sizes (square, 4 m/px): pick --size = (map side in m / 4) + 1,
e.g. 4097 for a 16.4 km map, 2049 for 8.2 km. Must be 4k+1.
"""
import argparse
import json
import math
import os
import time

import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage

DY = np.array([-1, -1, -1, 0, 0, 1, 1, 1], np.int64)
DX = np.array([-1, 0, 1, -1, 1, -1, 0, 1], np.int64)
DD = np.array([math.sqrt(2), 1.0, math.sqrt(2), 1.0, 1.0, math.sqrt(2), 1.0, math.sqrt(2)])

PX_FINE = 4.0      # metres per pixel in TF3
UPSAMPLE = 4       # coarse grid = 16 m/px


# ---------------------------------------------------------------------------
# Binary heap (min) on parallel arrays, for priority-flood
# ---------------------------------------------------------------------------
@njit(cache=True)
def _push(hk, hi, size, key, idx):
    j = size
    hk[j] = key
    hi[j] = idx
    while j > 0:
        p = (j - 1) >> 1
        if hk[p] <= hk[j]:
            break
        tk = hk[p]; hk[p] = hk[j]; hk[j] = tk
        ti = hi[p]; hi[p] = hi[j]; hi[j] = ti
        j = p
    return size + 1


@njit(cache=True)
def _pop(hk, hi, size):
    key = hk[0]
    idx = hi[0]
    size -= 1
    hk[0] = hk[size]
    hi[0] = hi[size]
    j = 0
    while True:
        l = 2 * j + 1
        if l >= size:
            break
        m = l
        r = l + 1
        if r < size and hk[r] < hk[l]:
            m = r
        if hk[m] >= hk[j]:
            break
        tk = hk[m]; hk[m] = hk[j]; hk[j] = tk
        ti = hi[m]; hi[m] = hi[j]; hi[j] = ti
        j = m
    return key, idx, size


@njit(cache=True)
def priority_flood(h, ocean, ny, nx, eps):
    """Fill depressions (+eps gradient). Returns filled heights and a
    topological order in which every cell's downhill receiver comes first."""
    N = ny * nx
    hf = h.copy()
    visited = np.zeros(N, np.bool_)
    order = np.empty(N, np.int64)
    hk = np.empty(N, np.float64)
    hi = np.empty(N, np.int64)
    size = 0
    no = 0
    for c in range(N):
        if ocean[c]:
            visited[c] = True
    for c in range(N):
        if ocean[c]:
            y = c // nx
            x = c - y * nx
            edge = False
            for k in range(8):
                yy = y + DY[k]
                xx = x + DX[k]
                if yy >= 0 and yy < ny and xx >= 0 and xx < nx:
                    if not ocean[yy * nx + xx]:
                        edge = True
                        break
            if edge:
                size = _push(hk, hi, size, hf[c], c)
            else:
                order[no] = c
                no += 1
    while size > 0:
        key, c, size = _pop(hk, hi, size)
        order[no] = c
        no += 1
        y = c // nx
        x = c - y * nx
        for k in range(8):
            yy = y + DY[k]
            xx = x + DX[k]
            if yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                continue
            n = yy * nx + xx
            if visited[n]:
                continue
            visited[n] = True
            lo = hf[c] + eps * DD[k]
            if hf[n] < lo:
                hf[n] = lo
            size = _push(hk, hi, size, hf[n], n)
    return hf, order, no


@njit(cache=True)
def flow_routing(hf, ocean, order, ny, nx, dx):
    """Steepest-descent (D8) receivers and drainage area (m^2)."""
    N = ny * nx
    rcv = np.arange(N)
    dr = np.ones(N)
    for c in range(N):
        if ocean[c]:
            continue
        y = c // nx
        x = c - y * nx
        best = 0.0
        br = c
        bd = 1.0
        for k in range(8):
            yy = y + DY[k]
            xx = x + DX[k]
            if yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                continue
            n = yy * nx + xx
            s = (hf[c] - hf[n]) / DD[k]
            if s > best:
                best = s
                br = n
                bd = DD[k]
        rcv[c] = br
        dr[c] = bd * dx
    A = np.full(N, dx * dx)
    for j in range(N - 1, -1, -1):
        c = order[j]
        r = rcv[c]
        if r != c:
            A[r] += A[c]
    return rcv, dr, A


@njit(cache=True)
def stream_power_step(h, ocean, order, rcv, dr, A, K, U, dt, m, a_c):
    """Implicit stream-power incision (n = 1) + uplift, in receiver order.
    Cells draining less than a_c are hillslopes: no fluvial incision."""
    N = h.size
    for j in range(N):
        c = order[j]
        if ocean[c]:
            continue
        r = rcv[c]
        if r == c or A[c] < a_c:
            h[c] += U[c] * dt
            continue
        F = K[c] * dt * A[c] ** m / dr[c]
        h[c] = (h[c] + U[c] * dt + F * h[r]) / (1.0 + F)


@njit(cache=True)
def diffuse(h2, ocean2, coef, nsub):
    """Explicit linear hillslope diffusion; ocean cells fixed."""
    ny, nx = h2.shape
    tmp = np.empty_like(h2)
    for s in range(nsub):
        for y in range(ny):
            ym = y - 1 if y > 0 else 0
            yp = y + 1 if y < ny - 1 else ny - 1
            for x in range(nx):
                if ocean2[y, x]:
                    tmp[y, x] = h2[y, x]
                    continue
                xm = x - 1 if x > 0 else 0
                xp = x + 1 if x < nx - 1 else nx - 1
                lap = h2[ym, x] + h2[yp, x] + h2[y, xm] + h2[y, xp] - 4.0 * h2[y, x]
                tmp[y, x] = h2[y, x] + coef * lap
        for y in range(ny):
            for x in range(nx):
                h2[y, x] = tmp[y, x]


@njit(cache=True)
def thermal(h, ocean, talus, rate, iters):
    """Talus/thermal erosion: slopes steeper than `talus` (m per pixel)
    shed material downhill."""
    ny, nx = h.shape
    delta = np.zeros_like(h)
    for it in range(iters):
        for y in range(ny):
            for x in range(nx):
                delta[y, x] = 0.0
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                if ocean[y, x]:
                    continue
                hc = h[y, x]
                dmax = 0.0
                dtot = 0.0
                for k in range(8):
                    d = hc - h[y + DY[k], x + DX[k]] - talus * DD[k]
                    if d > 0.0:
                        dtot += d
                        if d > dmax:
                            dmax = d
                if dmax <= 0.0:
                    continue
                move = rate * dmax * 0.5
                for k in range(8):
                    d = hc - h[y + DY[k], x + DX[k]] - talus * DD[k]
                    if d > 0.0:
                        delta[y + DY[k], x + DX[k]] += move * d / dtot
                delta[y, x] -= move
        for y in range(ny):
            for x in range(nx):
                h[y, x] += delta[y, x]


@njit(cache=True)
def hydraulic(h, ocean, n_drops, seed, max_steps, inertia, capacity, min_slope,
              erode, deposit, evap, gravity, bdy, bdx, bw):
    """Particle (droplet) hydraulic erosion on normalised heights."""
    np.random.seed(seed)
    ny, nx = h.shape
    nb = bdy.size
    for d in range(n_drops):
        x = np.random.random() * (nx - 2)
        y = np.random.random() * (ny - 2)
        if ocean[int(y), int(x)]:
            continue
        dirx = 0.0
        diry = 0.0
        speed = 1.0
        water = 1.0
        sed = 0.0
        for step in range(max_steps):
            ix = int(x)
            iy = int(y)
            fx = x - ix
            fy = y - iy
            h00 = h[iy, ix]
            h10 = h[iy, ix + 1]
            h01 = h[iy + 1, ix]
            h11 = h[iy + 1, ix + 1]
            gx = (h10 - h00) * (1 - fy) + (h11 - h01) * fy
            gy = (h01 - h00) * (1 - fx) + (h11 - h10) * fx
            hcur = h00 * (1 - fx) * (1 - fy) + h10 * fx * (1 - fy) + h01 * (1 - fx) * fy + h11 * fx * fy
            dirx = dirx * inertia - gx * (1 - inertia)
            diry = diry * inertia - gy * (1 - inertia)
            ln = math.sqrt(dirx * dirx + diry * diry)
            if ln < 1e-12:
                break
            dirx /= ln
            diry /= ln
            nxp = x + dirx
            nyp = y + diry
            if nxp < 0 or nyp < 0 or nxp >= nx - 1 or nyp >= ny - 1:
                break
            jx = int(nxp)
            jy = int(nyp)
            if ocean[jy, jx]:
                break  # sediment is lost to the sea
            gfx = nxp - jx
            gfy = nyp - jy
            hnew = (h[jy, jx] * (1 - gfx) * (1 - gfy) + h[jy, jx + 1] * gfx * (1 - gfy)
                    + h[jy + 1, jx] * (1 - gfx) * gfy + h[jy + 1, jx + 1] * gfx * gfy)
            dh = hnew - hcur
            cap = max(-dh, min_slope) * speed * water * capacity
            if sed > cap or dh > 0:
                if dh > 0:
                    amt = min(dh, sed)
                else:
                    amt = (sed - cap) * deposit
                sed -= amt
                h[iy, ix] += amt * (1 - fx) * (1 - fy)
                h[iy, ix + 1] += amt * fx * (1 - fy)
                h[iy + 1, ix] += amt * (1 - fx) * fy
                h[iy + 1, ix + 1] += amt * fx * fy
            else:
                amt = min((cap - sed) * erode, -dh)
                for b in range(nb):
                    yy = iy + bdy[b]
                    xx = ix + bdx[b]
                    if yy >= 0 and yy < ny and xx >= 0 and xx < nx:
                        h[yy, xx] -= amt * bw[b]
                sed += amt
            speed = math.sqrt(max(0.0, speed * speed - dh * gravity))
            water *= (1 - evap)
            x = nxp
            y = nyp


# ---------------------------------------------------------------------------
# Noise helpers (spectral synthesis)
# ---------------------------------------------------------------------------
def spectral_noise(n, rng, beta=2.0, lmin=None, lmax=None, pad=1.0):
    """Gaussian fractal noise with power spectrum ~ f^-beta, band-limited to
    wavelengths in [lmin, lmax] pixels. Normalised to mean 0, std 1.
    pad > 1 generates a larger periodic field and crops it (hides tiling)."""
    m = int(math.ceil(n * pad))
    white = rng.standard_normal((m, m)).astype(np.float32)
    F = np.fft.rfft2(white)
    fy = np.fft.fftfreq(m)[:, None]
    fx = np.fft.rfftfreq(m)[None, :]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    amp = f ** (-beta / 2.0)
    if lmax is not None:      # suppress wavelengths longer than lmax
        amp *= 1.0 - np.exp(-(f * lmax) ** 4)
    if lmin is not None:      # suppress wavelengths shorter than lmin
        amp *= np.exp(-(f * lmin) ** 2)
    amp[0, 0] = 0.0
    out = np.fft.irfft2(F * amp, s=(m, m))[:n, :n]
    out = out - out.mean()
    out /= out.std() + 1e-12
    return out


def warp(field, wy, wx, strength):
    n0, n1 = field.shape
    yy, xx = np.mgrid[0:n0, 0:n1].astype(np.float64)
    return ndimage.map_coordinates(field, [yy + strength * wy, xx + strength * wx],
                                   order=1, mode='reflect')


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def brush(radius):
    pts = []
    r = int(math.ceil(radius))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = math.hypot(dy, dx)
            if d < radius:
                pts.append((dy, dx, radius - d))
    a = np.array(pts)
    w = a[:, 2] / a[:, 2].sum()
    return a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), w


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: layout
# ---------------------------------------------------------------------------
def make_layout(nc, rng, water_frac, dxc):
    """Land/sea field, uplift and erodibility on the coarse grid."""
    side_m = (nc - 1) * dxc
    u, v = np.meshgrid(np.linspace(0, 1, nc), np.linspace(0, 1, nc))
    theta = rng.uniform(0, 2 * math.pi)
    # gradient: sea on one side of the map
    bias = (u - 0.5) * math.cos(theta) + (v - 0.5) * math.sin(theta)

    wy = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.5, pad=1.3)
    wx = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.5, pad=1.3)
    cont = spectral_noise(nc, rng, beta=2.8, lmax=nc * 0.8, lmin=nc * 0.012, pad=1.3)
    cont = warp(cont, wy, wx, nc * 0.06)
    land_field = -bias * 2.2 + 0.42 * cont

    thr = np.quantile(land_field, water_frac)
    ocean = land_field < thr
    # drop tiny islands and small inland "seas"
    lab, nlab = ndimage.label(~ocean, structure=np.ones((3, 3)))
    if nlab:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1))
        min_island = 0.15e6 / dxc ** 2  # 0.15 km^2
        small = np.isin(lab, np.where(sizes < min_island)[0] + 1)
        ocean |= small
    lab, nlab = ndimage.label(ocean, structure=np.ones((3, 3)))
    if nlab:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1))
        keep = np.zeros(nlab + 1, bool)
        keep[1:] = sizes >= min(sizes.max(), max(sizes.max() * 0.05, 2.0e6 / dxc ** 2))
        ocean = keep[lab]

    dist_in = ndimage.distance_transform_edt(~ocean) * dxc  # metres inland

    # mountain belts: ridged noise, warped
    rn = spectral_noise(nc, rng, beta=2.4, lmax=9000 / dxc, lmin=600 / dxc, pad=1.3)
    rn = warp(rn, wy, wx, nc * 0.04)
    ridged = (1.0 - np.abs(rn)) ** 2.0
    region = spectral_noise(nc, rng, beta=3.0, lmax=side_m * 0.7 / dxc, pad=1.3)
    region = warp(region, wx, wy, nc * 0.05)
    # inland gradient: plains near the coast, high ground further in
    inland = smoothstep(800.0, side_m * 0.7, dist_in) ** 1.2
    mtn = inland * smoothstep(-0.7, 1.3, region) * (0.4 + 0.6 * ridged)
    mtn = np.clip(mtn, 0, None) / max(np.quantile(mtn, 0.995), 1e-6)
    mtn = np.clip(mtn, 0, 1) ** 1.8
    U = 1e-3 * (0.02 + 0.98 * mtn)  # m/yr

    # rock erodibility: warped strata bands + blotches
    phi = rng.uniform(0, math.pi)
    sw = spectral_noise(nc, rng, beta=2.5, lmax=4000 / dxc, pad=1.3)
    coord = ((u * math.cos(phi) + v * math.sin(phi)) * side_m) / 1100.0 + 0.6 * sw
    strata = np.sin(2 * math.pi * coord)
    blot = spectral_noise(nc, rng, beta=2.2, lmax=6000 / dxc, lmin=400 / dxc, pad=1.3)
    K = 2.0e-5 * np.exp(0.35 * strata + 0.35 * blot)
    return land_field, thr, ocean, U, K, mtn, wy, wx


# ---------------------------------------------------------------------------
# Stage 2: landscape evolution
# ---------------------------------------------------------------------------
def evolve(ocean, U, K, mtn, rng, dxc, steps, dt, kd, a_c, s_crit):
    """Fluvial incision on channels (A > a_c), linear diffusion on hillslopes
    (keeps low-uplift country gently rolling) and a threshold slope s_crit
    (mountain hillslopes stand at their failure angle)."""
    nc = ocean.shape[0]
    h = (40.0 * mtn + 3.0 * np.abs(spectral_noise(nc, rng, beta=2.0, lmax=3000 / dxc))).astype(np.float64)
    h[ocean] = 0.0
    ocf = ocean.ravel().copy()
    Uf = U.ravel().copy()
    Kf = K.ravel().copy()
    coef = kd * dt / dxc ** 2
    nsub = max(1, int(math.ceil(coef / 0.2)))
    coef /= nsub
    for s in range(steps):
        hf, order, no = priority_flood(h.ravel(), ocf, nc, nc, 1e-4)
        assert no == nc * nc, "unreachable cells"
        rcv, dr, A = flow_routing(hf, ocf, order, nc, nc, dxc)
        stream_power_step(hf, ocf, order, rcv, dr, A, Kf, Uf, dt, 0.5, a_c)
        hn = hf.reshape(nc, nc)
        diffuse(hn, ocean, coef, nsub)
        thermal(hn, ocean, s_crit * dxc, 0.5, 2)
        h = hn
        if s % 20 == 0 or s == steps - 1:
            log(f"  evolution step {s + 1}/{steps}: max {h.max():.0f}, mean land {h[~ocean].mean():.1f}")
    return h


# ---------------------------------------------------------------------------
# Stage 5: water
# ---------------------------------------------------------------------------
def carve_rivers(h, ocean, a_min, h_hi, depth, width_coef, bank_slope):
    ny, nx = h.shape
    hf, order, no = priority_flood(h.ravel().astype(np.float64), ocean.ravel(), ny, nx, 1e-3)
    rcv, dr, A = flow_routing(hf, ocean.ravel(), order, ny, nx, PX_FINE)
    A = A.reshape(ny, nx)
    hf = hf.reshape(ny, nx)
    chan = (A > a_min) & ~ocean
    h_lo = 0.35 * h_hi
    hc = hf
    # bed profile: below 0 in the lower course, rising to the terrain upstream
    t = np.clip((hc - h_lo) / (h_hi - h_lo), 0.0, 1.0)
    bed = (1 - t) * (-depth) + t * hc
    active = chan & (t < 1.0)
    if not active.any():
        return h, 0, A
    hw = np.clip(0.5 * width_coef * np.sqrt(A), 6.0, 70.0) * (1.0 - 0.6 * t)
    d, (iy, ix) = ndimage.distance_transform_edt(~active, return_indices=True)
    d = d * PX_FINE
    target = bed[iy, ix] + np.maximum(0.0, d - hw[iy, ix]) * bank_slope
    out = np.minimum(h, target)
    n_river_px = int((out < 0)[~ocean].sum())
    return out, n_river_px, A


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


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def hillshade(h, dx, az=315.0, alt=40.0, zf=1.5):
    gy, gx = np.gradient(h * zf, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    azr = math.radians(360 - az + 90)
    altr = math.radians(alt)
    hs = np.sin(altr) * np.cos(slope) + np.cos(altr) * np.sin(slope) * np.cos(azr - aspect)
    return np.clip(hs, 0, 1)


def colorize(h, dx):
    stops = np.array([
        [-80, 18, 52, 86], [-8, 38, 92, 132], [-0.01, 70, 130, 160],
        [0.0, 196, 190, 150], [4, 122, 150, 88], [80, 96, 138, 72],
        [300, 132, 140, 86], [600, 150, 128, 96], [900, 130, 112, 100],
        [1200, 168, 160, 156], [1600, 240, 240, 240]], float)
    rgb = np.empty(h.shape + (3,))
    for c in range(3):
        rgb[..., c] = np.interp(h, stops[:, 0], stops[:, c + 1])
    hs = hillshade(h, dx)
    land = h >= 0
    shade = np.where(land, 0.35 + 0.85 * hs, 0.85 + 0.15 * hs)
    return np.clip(rgb * shade[..., None], 0, 255).astype(np.uint8)


def dbg_crop(h, ocean, prefix):
    n = h.shape[0]
    c0 = n // 2 - 512
    crop = np.where(ocean, -20.0, h)[c0:c0 + 1024, c0:c0 + 1024]
    Image.fromarray(colorize(crop, PX_FINE)).save(prefix + "_crop.png")


def write_png16(path, h, lo, hi):
    img = np.round((h - lo) / (hi - lo) * 65535.0)
    img = np.clip(img, 0, 65535).astype(np.uint16)
    Image.fromarray(img).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--size", type=int, default=4097, help="heightmap side in px (4k+1); 4097 = 16.4 km")
    ap.add_argument("--water", type=float, default=0.22, help="fraction of the map that is sea")
    ap.add_argument("--relief", type=float, default=1100.0, help="height of the high peaks in m")
    ap.add_argument("--steps", type=int, default=120, help="landscape-evolution iterations")
    ap.add_argument("--drops", type=float, default=0.12, help="erosion droplets per pixel")
    ap.add_argument("--river-area", type=float, default=25.0, help="drainage area (km^2) for a river")
    ap.add_argument("--river-height", type=float, default=14.0,
                    help="rivers are carved to hold water where the valley floor is below ~this (m)")
    ap.add_argument("--out", default="out/tf3_map", help="output path prefix")
    ap.add_argument("--debug", action="store_true", help="write previews of intermediate stages")
    args = ap.parse_args()

    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n = args.size
    assert (n - 1) % UPSAMPLE == 0, "--size must be 4k+1 (e.g. 2049, 4097)"
    nc = (n - 1) // UPSAMPLE + 1
    dxc = PX_FINE * UPSAMPLE
    rng = np.random.default_rng(args.seed)
    log(f"seed {args.seed}: {n}x{n} px = {(n - 1) * PX_FINE / 1000:.1f} km; coarse grid {nc}x{nc} @ {dxc:.0f} m")

    # 1. layout
    land_field, thr, ocean_c, U, K, mtn, wy, wx = make_layout(nc, rng, args.water, dxc)
    log(f"layout: sea {ocean_c.mean() * 100:.0f}%")

    # 2. evolution
    s_crit = math.tan(math.radians(31.0))
    hc = evolve(ocean_c, U, K, mtn, rng, dxc, args.steps, dt=3.0e4, kd=0.04,
                a_c=0.12e6, s_crit=s_crit)
    scale = args.relief / np.quantile(hc[~ocean_c], 0.999)
    hc *= scale
    thermal(hc, ocean_c, s_crit * dxc, 0.5, 40)   # re-impose threshold slopes after scaling
    log(f"evolution done; scaled x{scale:.3f}")
    if args.debug:
        Image.fromarray(colorize(np.where(ocean_c, -20.0, hc), dxc)).save(f"{args.out}_dbg1_evolved.png")

    # 3. upsample + detail
    gi = np.linspace(0, nc - 1, n)
    yy, xx = np.meshgrid(gi, gi, indexing='ij')
    h = ndimage.map_coordinates(hc, [yy, xx], order=3, mode='nearest', prefilter=True)
    # signed distance to the coarse coastline (m, + = sea), upsampled smoothly
    sd_c = (ndimage.distance_transform_edt(ocean_c) - ndimage.distance_transform_edt(~ocean_c)) * dxc
    sd = ndimage.map_coordinates(sd_c, [yy, xx], order=3, mode='nearest')
    del yy, xx
    coast_detail = spectral_noise(n, rng, beta=2.0, lmax=900 / PX_FINE, lmin=1.5)
    ocean = (sd + 22.0 * coast_detail) > 0.0
    del sd, coast_detail
    # tidy: drop specks
    ocean = ndimage.binary_opening(ocean, iterations=1)
    lab, nl = ndimage.label(~ocean, structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1))
    ocean |= np.isin(lab, np.where(sizes < 0.05e6 / PX_FINE ** 2)[0] + 1)
    del lab
    lab, nl = ndimage.label(ocean, structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1))
    keep = np.zeros(nl + 1, bool)
    keep[1:] = sizes >= min(sizes.max(), max(sizes.max() * 0.02, 1.0e6 / PX_FINE ** 2))
    ocean = keep[lab]
    del lab

    gy, gx = np.gradient(h, PX_FINE)
    slope = np.hypot(gx, gy)
    del gy, gx
    slope_s = ndimage.gaussian_filter(slope, 6)
    det = spectral_noise(n, rng, beta=2.3, lmax=500 / PX_FINE, lmin=1.2)
    rid = 1.0 - np.abs(spectral_noise(n, rng, beta=2.0, lmax=250 / PX_FINE, lmin=1.5))
    amp = 0.25 + 9.0 * np.clip(slope_s, 0, 0.9)
    h += amp * (0.6 * det + 0.8 * (rid - 0.5) * np.clip(slope_s * 2.5, 0, 1))
    del det, rid, slope, amp
    log("upsampled + detail")
    if args.debug:
        dbg_crop(h, ocean, f"{args.out}_dbg2_detail")

    # 4. erosion at 4 m/px
    H = 100.0
    hn = h / H
    by, bx, bw = brush(3.0)
    nd = int(args.drops * n * n)
    hydraulic(hn, ocean, nd, args.seed, 80, 0.05, 6.0, 0.002, 0.3, 0.25, 0.012, 4.0, by, bx, bw)
    h = hn * H
    del hn
    log(f"hydraulic erosion: {nd:,} droplets")
    thermal(h, ocean, math.tan(math.radians(36)) * PX_FINE, 0.5, 10)
    log("thermal erosion")
    if args.debug:
        dbg_crop(h, ocean, f"{args.out}_dbg3_eroded")

    # 5. water
    d_sea = ndimage.distance_transform_edt(ocean) * PX_FINE
    h_sea = -(1.5 + 70.0 * (1.0 - np.exp(-d_sea / 1800.0)))
    h = np.where(ocean, np.minimum(h, h_sea), h)
    d_land = ndimage.distance_transform_edt(~ocean) * PX_FINE
    floor = np.minimum(0.4 + 0.004 * d_land, 3.0)
    h = np.where(ocean, h, np.maximum(h, floor))
    del d_sea, d_land, floor, h_sea
    h, n_riv, A = carve_rivers(h, ocean, args.river_area * 1e6, args.river_height,
                               depth=3.0, width_coef=0.0065, bank_slope=0.07)
    h = fill_isolated_water(h, ocean)
    h = ndimage.gaussian_filter(h, 0.6)
    h = fill_isolated_water(h, ocean)
    log(f"water: rivers {n_riv * PX_FINE ** 2 / 1e6:.2f} km^2 of channel")

    # 6. export
    lo = math.floor(h.min() / 10.0) * 10.0
    hi = math.ceil(h.max() / 10.0) * 10.0
    png = f"{args.out}_heightmap.png"
    write_png16(png, h, lo, hi)
    land = h >= 0
    gy, gx = np.gradient(h, PX_FINE)
    s = np.hypot(gx, gy)[land]
    stats = {
        "file": png,
        "size_px": n,
        "map_side_km": (n - 1) * PX_FINE / 1000,
        "seed": args.seed,
        "import_settings": {"Minimum Height": lo, "Maximum Height": hi, "Water Level": 0},
        "land_fraction": round(float(land.mean()), 3),
        "height_m": {"min": round(float(h.min()), 1), "max": round(float(h.max()), 1),
                      "land_median": round(float(np.median(h[land])), 1)},
        "land_slope_share": {"<3%": round(float((s < 0.03).mean()), 3),
                              "<8%": round(float((s < 0.08).mean()), 3),
                              ">40%": round(float((s > 0.40).mean()), 3)},
        "river_water_km2": round(n_riv * PX_FINE ** 2 / 1e6, 2),
    }
    with open(f"{args.out}_settings.json", "w") as f:
        json.dump(stats, f, indent=2)
    step = max(1, n // 2048)
    small = h[::step, ::step]
    Image.fromarray(colorize(small, PX_FINE * step)).save(f"{args.out}_preview.png")
    c0 = n // 2 - 512
    Image.fromarray(colorize(h[c0:c0 + 1024, c0:c0 + 1024], PX_FINE)).save(f"{args.out}_preview_crop.png")
    log("written: " + ", ".join([png, f"{args.out}_preview.png", f"{args.out}_settings.json"]))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
