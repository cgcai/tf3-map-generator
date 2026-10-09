"""Stage 1: the paleo-landscape before the post-glacial sea-level rise.

Modelled on the tropical South China coast (eastern Guangdong / southern
Fujian: Shantou, the Han River delta, Xiamen). Granite hill massifs are
separated by lowland basins, and ranges inland trend NE-SW, parallel to the
coast. A low coastal belt will later drown into bays and estuaries. Land and
sea here are the *paleo* coast: the evolution grades every valley to it, and
the transgression stage then floods the lower valleys.
"""
import math

import numpy as np
from scipy import ndimage

from .noise import spectral_noise, warp, smoothstep


def _largest_component(mask):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n <= 1:
        return mask
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def make_layout(nc, rng, dxc, P):
    """Paleo land/sea, uplift, erodibility, diffusivity and initial surface
    on the coarse grid. Returns ocean, U, K, h0, zones."""
    side_m = (nc - 1) * dxc
    u, v = np.meshgrid(np.linspace(0, 1, nc), np.linspace(0, 1, nc))
    # The open sea runs along one whole map edge: 0 = east (+x), 1 = south
    # (+y), 2 = west, 3 = north. A sea in a corner leaves strips of land
    # dangling along the far side of the bays.
    edge = int(rng.integers(4))
    theta = edge * math.pi / 2 + rng.uniform(-0.2, 0.2)
    bias = (u - 0.5) * math.cos(theta) + (v - 0.5) * math.sin(theta)
    # structural trend: ranges, basins and strata run roughly parallel to
    # the coast, as the NE-SW Cathaysian trend does in South China
    trend = theta + math.pi / 2 + rng.uniform(-0.35, 0.35)

    # smooth displacement fields: a warp with short-wavelength content folds
    # over itself and shreds whatever it is applied to
    wy = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.5, lmin=1500 / dxc, pad=1.3)
    wx = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.5, lmin=1500 / dxc, pad=1.3)

    # paleo coastline: broad and gently curved; the drowned valleys will
    # make the final coast intricate
    cont = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.8, lmin=1500 / dxc, pad=1.3)
    cont = warp(cont, wy, wx, nc * 0.05)
    land_field = -bias * 2.2 + 0.35 * cont
    ocean = land_field < np.quantile(land_field, P["paleo_sea"])
    # pin a strip of open sea (noise-varied width) along the whole sea edge
    yy, xx = np.mgrid[0:nc, 0:nc]
    d_edge = [nc - 1 - xx, nc - 1 - yy, xx, yy][edge] * dxc
    ocean |= d_edge < P["sea_strip"] * (1.0 + 0.5 * np.clip(cont, -1.5, 1.5))
    ocean = _largest_component(ocean)
    ocean = ~_largest_component(~ocean)          # no islands on the paleo coast
    land = ~ocean
    dist_in = ndimage.distance_transform_edt(land) * dxc

    def lq(f, q):
        return float(np.quantile(f[land], q))

    # Terrain provinces, placed relative to the sea edge: `across` runs from
    # the sea edge (0) to the opposite edge (1), `along` parallel to the
    # coast. A composite of South China / SE Asian landscapes: the ranges
    # in one inland area, tower karst (Guilin) in a lowland basin on the
    # other side, red-bed mesas (Danxiashan) between, granite hill country
    # and basins elsewhere, rias and a delta on the coast.
    across = d_edge / side_m
    along = [yy, xx, yy, xx][edge] * dxc / side_m
    side = rng.choice([0.27, 0.73])                    # mountains on one side ...

    def province(ca, cl, ra, rl):
        """Smooth province mask: a noise-warped ellipse in (across, along)."""
        nz = spectral_noise(nc, rng, beta=3.0, lmax=8000 / dxc, lmin=1500 / dxc, pad=1.3)
        e = np.hypot((across - ca) / ra, (along - cl) / rl) + 0.22 * nz
        return 1.0 - smoothstep(0.75, 1.1, e)

    mreg = province(P["mtn_across"], side, P["mtn_ra"], P["mtn_rl"])
    karst = province(P["karst_across"], 1.0 - side, P["karst_ra"], P["karst_rl"])   # ... karst on the other
    plat = province(P["danxia_across"], 0.5 + 0.15 * (side - 0.5), P["danxia_ra"], P["danxia_rl"])
    plat *= (1.0 - mreg) * (1.0 - karst) * (dist_in > 2500.0)
    karst *= 1.0 - mreg

    region = spectral_noise(nc, rng, beta=3.0, lmax=side_m * 0.6 / dxc, pad=1.3)
    inland = smoothstep(0.0, side_m * 0.65, dist_in) + 0.2 * region

    # Granite hill massifs and the lowland basins between them, elongated
    # along the trend. Near the coast the basins become bays, inland they
    # become flat valley plains; the karst province is one such plain.
    hm = spectral_noise(nc, rng, beta=3.0, lmax=9000 / dxc, lmin=1800 / dxc, pad=1.3,
                        aniso=(trend, 1.8))
    hm = warp(hm, wy, wx, nc * 0.03)
    zh = inland + P["basin_amp"] * hm
    q0 = lq(zh, P["frac_low"])
    hill = smoothstep(q0 - 0.07, q0 + 0.07, zh) * (1.0 - karst)

    # The ranges fill their province with ridges along the trend; uplift
    # varies along each ridge, so crests have saddles and valleys reach far
    # in: passes, not solid blocks.
    rm = spectral_noise(nc, rng, beta=3.0, lmax=14000 / dxc, lmin=3000 / dxc, pad=1.3,
                        aniso=(trend, P["range_aniso"]))
    rm = warp(rm, wy, wx, nc * 0.03)
    mtn = mreg ** 1.5 * (0.45 + 0.55 * smoothstep(-1.0, 1.0, rm))
    sad = spectral_noise(nc, rng, beta=2.6, lmax=6000 / dxc, lmin=1500 / dxc, pad=1.3,
                         aniso=(trend + math.pi / 2, 1.5))
    saddle = 1.0 - P["saddle_depth"] * smoothstep(-0.2, 1.2, sad)

    hn = spectral_noise(nc, rng, beta=2.6, lmax=7000 / dxc, lmin=2000 / dxc, pad=1.3,
                        aniso=(trend, 1.5))
    U = (P["u_low"] + (P["u_hill"] - P["u_low"]) * hill * np.clip(1.0 + 0.35 * hn, 0.3, 2.0)
         + P["u_mtn"] * mtn ** 2 * saddle)
    U[ocean] = 0.0

    # rock erodibility: strata striking along the trend + blotches; the
    # basins are softer sediment
    sw = spectral_noise(nc, rng, beta=2.5, lmax=4000 / dxc, pad=1.3)
    phi = trend + math.pi / 2
    coord = ((u * math.cos(phi) + v * math.sin(phi)) * side_m) / 1100.0 + 0.6 * sw
    strata = np.sin(2 * math.pi * coord)
    blot = spectral_noise(nc, rng, beta=2.2, lmax=6000 / dxc, lmin=400 / dxc, pad=1.3)
    K = P["k"] * np.exp(0.3 * strata + 0.3 * blot) * (1.0 + 0.6 * (1.0 - hill))

    # initial surface: a gently rising coastal plain, a little higher where
    # the hills and ranges will rise
    n0 = np.abs(spectral_noise(nc, rng, beta=2.2, lmax=2000 / dxc, lmin=50 / dxc))
    h0 = 1.0 + P["plain_grad"] * dist_in + 2.0 * n0 + 20.0 * hill + 60.0 * mtn
    h0[ocean] = 0.0

    # hillslope diffusivity: rounded hills, sharp finely dissected ranges
    kd = P["kd"] + (P["kd_mtn"] - P["kd"]) * mtn
    s_c = np.full(kd.shape, math.tan(math.radians(P["s_c_deg"])))
    zones = {"hill": hill, "mtn": mtn, "plat": plat, "karst": karst, "dist_in": dist_in, "kd": kd,
             "s_c": s_c, "across": across, "along": along, "karst_along": 1.0 - side,
             "theta": theta, "trend": trend, "edge": edge}
    return ocean, U, K, h0, zones
