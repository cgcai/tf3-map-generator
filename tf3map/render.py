"""Shaded-relief previews and 16-bit PNG output."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from . import xp
from .common import PX_FINE

_ELEVATION_STOPS = np.array(
    [
        [-80, 18, 52, 86],
        [-8, 38, 92, 132],
        [-0.01, 70, 130, 160],
        [0.0, 196, 190, 150],
        [1.2, 150, 160, 105],
        [4, 122, 150, 88],
        [80, 96, 138, 72],
        [300, 132, 140, 86],
        [600, 150, 128, 96],
        [900, 130, 112, 100],
        [1200, 168, 160, 156],
        [1600, 240, 240, 240],
    ],
    dtype=float,
)


def center_crop_slice(shape: tuple[int, int], size: int = 1024) -> tuple[slice, slice]:
    """Return a centred ``(slice_y, slice_x)`` clamped to *shape* (safe for ``n < size``)."""
    ny, nx = shape
    sy = min(size, ny)
    sx = min(size, nx)
    cy = ny // 2 - sy // 2
    cx = nx // 2 - sx // 2
    return slice(cy, cy + sy), slice(cx, cx + sx)


def hillshade(h: Any, dx: float, az: float = 315.0, alt: float = 40.0, zf: float = 1.5) -> Any:
    """Hillshade (0..1) on the active backend (returns a backend array)."""
    X = xp.np
    gy, gx = X.gradient(xp.dev(h) * zf, dx)
    slope = X.arctan(X.hypot(gx, gy))
    aspect = X.arctan2(-gx, gy)
    azr = math.radians(360 - az + 90)
    altr = math.radians(alt)
    hs = np.sin(altr) * X.cos(slope) + np.cos(altr) * X.sin(slope) * X.cos(azr - aspect)
    return X.clip(hs, 0, 1)


def colorize(h: np.ndarray, dx: float) -> np.ndarray:
    """RGB (uint8) shaded relief of heights *h*; large maps run on GPU when available."""
    with xp.cpu(not xp.big(h)):
        return _colorize(h, dx)


@xp.stage
def _colorize(h: np.ndarray, dx: float) -> np.ndarray:
    X = xp.np
    hd = xp.dev(h)
    rgb = X.empty(hd.shape + (3,))
    for c in range(3):
        rgb[..., c] = X.interp(hd, xp.dev(_ELEVATION_STOPS[:, 0]), xp.dev(_ELEVATION_STOPS[:, c + 1]))
    hs = hillshade(hd, dx)
    land = hd >= 0
    shade = X.where(land, 0.35 + 0.85 * hs, 0.85 + 0.15 * hs)
    return xp.host(X.clip(rgb * shade[..., None], 0, 255).astype(np.uint8))


def dbg_crop(h: np.ndarray, ocean: np.ndarray, prefix: str) -> None:
    """Write a centred 1024x1024 (or full-map if smaller) shaded debug crop."""
    sl = center_crop_slice(h.shape)
    crop = np.where(ocean, -20.0, h)[sl]
    Image.fromarray(colorize(crop, PX_FINE)).save(prefix + "_crop.png")


def write_png16(path: str, h: np.ndarray, lo: float, hi: float) -> None:
    """Write *h* linearly scaled from ``[lo, hi]`` to a 16-bit grayscale PNG."""
    if hi <= lo:
        raise ValueError(f"write_png16 requires hi > lo, got lo={lo}, hi={hi}")
    img = np.round((h - lo) / (hi - lo) * 65535.0)
    img = np.clip(img, 0, 65535).astype(np.uint16)
    Image.fromarray(img).save(path)
