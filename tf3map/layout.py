"""Stage 1 (``ria_coast``): the paleo-landscape before post-glacial sea-level rise.

Modelled on the tropical South China coast (eastern Guangdong / southern
Fujian: Shantou, the Han River delta, Xiamen). Granite hill massifs are
separated by lowland basins, and ranges inland trend NE-SW, parallel to the
coast. Land and sea here are the *paleo* coast: evolution grades every valley
to it, and the transgression stage then floods the lower valleys.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import ndimage

from .grid_utils import largest_component
from .noise import smoothstep, spectral_noise, warp


def _build_paleo_coast(
    nc: int,
    rng: np.random.Generator,
    dxc: float,
    P: Mapping[str, Any],
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[int, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Choose the open-sea edge, warp fields, and initial paleo land/sea mask."""
    edge = int(rng.integers(4))
    theta = edge * math.pi / 2 + rng.uniform(-0.2, 0.2)
    bias = (u - 0.5) * math.cos(theta) + (v - 0.5) * math.sin(theta)
    trend = theta + math.pi / 2 + rng.uniform(-0.35, 0.35)

    wy = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.5, lmin=1500 / dxc, pad=1.3)
    wx = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.5, lmin=1500 / dxc, pad=1.3)

    cont = spectral_noise(nc, rng, beta=3.0, lmax=nc * 0.8, lmin=1500 / dxc, pad=1.3)
    cont = warp(cont, wy, wx, nc * 0.05)
    land_field = -bias * 2.2 + 0.35 * cont
    ocean = land_field < np.quantile(land_field, P["paleo_sea"])

    yy, xx = np.mgrid[0:nc, 0:nc]
    d_edge = [nc - 1 - xx, nc - 1 - yy, xx, yy][edge] * dxc
    ocean |= d_edge < P["sea_strip"] * (1.0 + 0.5 * np.clip(cont, -1.5, 1.5))
    ocean = largest_component(ocean, conn8=True)
    ocean = ~largest_component(~ocean, conn8=True)  # no islands on the paleo coast
    dist_in = ndimage.distance_transform_edt(~ocean) * dxc
    return edge, theta, trend, wy, wx, ocean, d_edge, dist_in


def _build_provinces(
    nc: int,
    rng: np.random.Generator,
    dxc: float,
    side_m: float,
    P: Mapping[str, Any],
    edge: int,
    d_edge: np.ndarray,
    dist_in: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Place mountain, tower-karst, and Danxia provinces in (across, along) coordinates."""
    yy, xx = np.mgrid[0:nc, 0:nc]
    across = d_edge / side_m
    along = [yy, xx, yy, xx][edge] * dxc / side_m
    side = float(rng.choice([0.27, 0.73]))

    def province(ca: float, cl: float, ra: float, rl: float) -> np.ndarray:
        nz = spectral_noise(nc, rng, beta=3.0, lmax=8000 / dxc, lmin=1500 / dxc, pad=1.3)
        e = np.hypot((across - ca) / ra, (along - cl) / rl) + 0.22 * nz
        return 1.0 - smoothstep(0.75, 1.1, e)

    mreg = province(P["mtn_across"], side, P["mtn_ra"], P["mtn_rl"])
    karst = province(P["karst_across"], 1.0 - side, P["karst_ra"], P["karst_rl"])
    plat = province(P["danxia_across"], 0.5 + 0.15 * (side - 0.5), P["danxia_ra"], P["danxia_rl"])
    plat *= (1.0 - mreg) * (1.0 - karst) * (dist_in > 2500.0)
    karst *= 1.0 - mreg
    return across, along, side, mreg, karst, plat


def make_layout(
    nc: int,
    rng: np.random.Generator,
    dxc: float,
    P: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Paleo land/sea, uplift, erodibility, diffusivity and initial surface on
    the coarse grid. Returns ``(ocean, U, K, h0, zones)``."""
    side_m = (nc - 1) * dxc
    u, v = np.meshgrid(np.linspace(0, 1, nc), np.linspace(0, 1, nc))

    edge, theta, trend, wy, wx, ocean, d_edge, dist_in = _build_paleo_coast(nc, rng, dxc, P, u, v)
    land = ~ocean
    across, along, side, mreg, karst, plat = _build_provinces(nc, rng, dxc, side_m, P, edge, d_edge, dist_in)

    region = spectral_noise(nc, rng, beta=3.0, lmax=side_m * 0.6 / dxc, pad=1.3)
    inland = smoothstep(0.0, side_m * 0.65, dist_in) + 0.2 * region

    hm = spectral_noise(nc, rng, beta=3.0, lmax=9000 / dxc, lmin=1800 / dxc, pad=1.3, aniso=(trend, 1.8))
    hm = warp(hm, wy, wx, nc * 0.03)
    zh = inland + P["basin_amp"] * hm
    q0 = float(np.quantile(zh[land], P["frac_low"]))
    hill = smoothstep(q0 - 0.07, q0 + 0.07, zh) * (1.0 - karst)

    rm = spectral_noise(
        nc, rng, beta=3.0, lmax=14000 / dxc, lmin=3000 / dxc, pad=1.3, aniso=(trend, P["range_aniso"])
    )
    rm = warp(rm, wy, wx, nc * 0.03)
    mtn = mreg ** 1.5 * (0.45 + 0.55 * smoothstep(-1.0, 1.0, rm))
    sad = spectral_noise(
        nc, rng, beta=2.6, lmax=6000 / dxc, lmin=1500 / dxc, pad=1.3, aniso=(trend + math.pi / 2, 1.5)
    )
    saddle = 1.0 - P["saddle_depth"] * smoothstep(-0.2, 1.2, sad)

    hn = spectral_noise(nc, rng, beta=2.6, lmax=7000 / dxc, lmin=2000 / dxc, pad=1.3, aniso=(trend, 1.5))
    U = (
        P["u_low"]
        + (P["u_hill"] - P["u_low"]) * hill * np.clip(1.0 + 0.35 * hn, 0.3, 2.0)
        + P["u_mtn"] * mtn ** 2 * saddle
    )
    U[ocean] = 0.0

    sw = spectral_noise(nc, rng, beta=2.5, lmax=4000 / dxc, pad=1.3)
    phi = trend + math.pi / 2
    coord = ((u * math.cos(phi) + v * math.sin(phi)) * side_m) / 1100.0 + 0.6 * sw
    strata = np.sin(2 * math.pi * coord)
    blot = spectral_noise(nc, rng, beta=2.2, lmax=6000 / dxc, lmin=400 / dxc, pad=1.3)
    K = P["k"] * np.exp(0.3 * strata + 0.3 * blot) * (1.0 + 0.6 * (1.0 - hill))

    n0 = np.abs(spectral_noise(nc, rng, beta=2.2, lmax=2000 / dxc, lmin=50 / dxc))
    h0 = 1.0 + P["plain_grad"] * dist_in + 2.0 * n0 + 20.0 * hill + 60.0 * mtn
    h0[ocean] = 0.0

    kd = P["kd"] + (P["kd_mtn"] - P["kd"]) * mtn
    s_c = np.full(kd.shape, math.tan(math.radians(P["s_c_deg"])))
    zones: dict[str, Any] = {
        "hill": hill,
        "mtn": mtn,
        "plat": plat,
        "karst": karst,
        "dist_in": dist_in,
        "kd": kd,
        "s_c": s_c,
        "across": across,
        "along": along,
        "karst_along": 1.0 - side,
        "theta": theta,
        "trend": trend,
        "edge": edge,
    }
    return ocean, U, K, h0, zones
