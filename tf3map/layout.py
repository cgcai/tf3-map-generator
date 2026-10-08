"""Stage 1: land/sea, uplift, erodibility and the initial surface."""
import math

import numpy as np
from scipy import ndimage

from .noise import spectral_noise, warp, smoothstep


def make_layout(nc, rng, water_frac, dxc, P):
    """Land/sea field, uplift, erodibility and initial surface on the
    coarse grid."""
    side_m = (nc - 1) * dxc
    u, v = np.meshgrid(np.linspace(0, 1, nc), np.linspace(0, 1, nc))
    theta = rng.uniform(0, 2 * math.pi)
    # gradient: sea on one side of the map
    bias = (u - 0.5) * math.cos(theta) + (v - 0.5) * math.sin(theta)

    # smooth displacement fields: a warp with short-wavelength content folds
    # over itself and shreds whatever it is applied to
    wy = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.5, lmin=1500 / dxc, pad=1.3)
    wx = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.5, lmin=1500 / dxc, pad=1.3)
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
    land = ~ocean

    def land_quantile(f, q):
        return float(np.quantile(f[land], q))

    # broad inland trend + regional noise: lowland near the coast, high
    # ground inland, but not following the coastline contour exactly
    region = spectral_noise(nc, rng, beta=3.0, lmax=side_m * 0.6 / dxc, pad=1.3)
    region = warp(region, wx, wy, nc * 0.05)
    inland = smoothstep(0.0, side_m * 0.6, dist_in) + 0.25 * region

    # Hill zone: the inland trend broken up by 1.5-5 km noise so hill spurs
    # reach into the plain and lowland bays reach into the hills.
    mid = spectral_noise(nc, rng, beta=2.6, lmax=5000 / dxc, lmin=800 / dxc, pad=1.3)
    mid = warp(mid, wy, wx, nc * 0.03)
    hz = inland + 0.12 * mid
    f_plain = 1.0 - P["frac_hill"] - P["frac_mtn"]
    q0 = land_quantile(hz, f_plain)
    hill = smoothstep(q0 - 0.06, q0 + 0.06, hz)

    # Mountain belts: crests of warped ridged noise (elongated ranges with
    # spurs, saddles and passes), weighted toward the interior. The belt
    # intensity ramps up over a band of quantiles, so ranges rise out of
    # foothills instead of standing as a wall.
    rn = spectral_noise(nc, rng, beta=2.6, lmax=11000 / dxc, lmin=2500 / dxc, pad=1.3)
    rn = warp(rn, wy, wx, nc * 0.05)
    belt = np.clip(1.0 - 0.7 * np.abs(rn), 0.0, None) ** 2.5
    mz = belt * smoothstep(0.15, 0.85, inland + 0.08 * mid)
    q_lo = land_quantile(mz, 1.0 - 1.8 * P["frac_mtn"])
    q_hi = land_quantile(mz, 1.0 - 0.25 * P["frac_mtn"])
    mtn = smoothstep(q_lo, q_hi, mz)
    # hill uplift varies only on long wavelengths: higher and lower hill
    # country, but no isolated mounds
    hn = spectral_noise(nc, rng, beta=2.6, lmax=7000 / dxc, lmin=2000 / dxc, pad=1.3)
    U = (P["u_plain"] + (P["u_hill"] - P["u_plain"]) * hill * np.clip(1.0 + 0.4 * hn, 0.3, 2.0)
         + P["u_mtn"] * mtn ** 2)
    U[ocean] = 0.0
    rank = hz

    # rock erodibility: warped strata bands + blotches
    phi = rng.uniform(0, math.pi)
    sw = spectral_noise(nc, rng, beta=2.5, lmax=4000 / dxc, pad=1.3)
    coord = ((u * math.cos(phi) + v * math.sin(phi)) * side_m) / 1100.0 + 0.6 * sw
    strata = np.sin(2 * math.pi * coord)
    blot = spectral_noise(nc, rng, beta=2.2, lmax=6000 / dxc, lmin=400 / dxc, pad=1.3)
    K = P["k"] * np.exp(0.35 * strata + 0.35 * blot)

    # initial surface: a gently rising coastal plain plus low-amplitude
    # relief, a little higher where the mountains will rise
    n0 = np.abs(spectral_noise(nc, rng, beta=2.2, lmax=2000 / dxc, lmin=50 / dxc))
    h0 = 1.0 + P["plain_grad"] * dist_in + 2.0 * n0 + 30.0 * hill + 60.0 * mtn
    h0[ocean] = 0.0
    # hillslope diffusivity: soft, rounded hills; sharp, finely dissected
    # mountains
    kd = P["kd"] + (P["kd_mtn"] - P["kd"]) * mtn
    zones = {"hill": hill, "mtn": mtn, "rank": rank, "dist_in": dist_in, "kd": kd}
    return land_field, thr, ocean, U, K, h0, zones, wy, wx
