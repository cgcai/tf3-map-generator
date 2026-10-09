"""Shaded-relief previews and 16-bit PNG output."""
import math

import numpy as np
from PIL import Image

from . import xp
from .common import PX_FINE


def hillshade(h, dx, az=315.0, alt=40.0, zf=1.5):
    """Hillshade (0..1) on the active backend (returns a backend array)."""
    X = xp.np
    gy, gx = X.gradient(xp.dev(h) * zf, dx)
    slope = X.arctan(X.hypot(gx, gy))
    aspect = X.arctan2(-gx, gy)
    azr = math.radians(360 - az + 90)
    altr = math.radians(alt)
    hs = np.sin(altr) * X.cos(slope) + np.cos(altr) * X.sin(slope) * X.cos(azr - aspect)
    return X.clip(hs, 0, 1)

def colorize(h, dx):
    """RGB (uint8) shaded relief of the heights `h` (a numpy array); large
    maps are rendered on the GPU if there is one."""
    with xp.cpu(not xp.big(h)):
        return _colorize(h, dx)

@xp.stage
def _colorize(h, dx):
    X = xp.np
    stops = np.array([
        [-80, 18, 52, 86], [-8, 38, 92, 132], [-0.01, 70, 130, 160],
        [0.0, 196, 190, 150], [1.2, 150, 160, 105], [4, 122, 150, 88], [80, 96, 138, 72],
        [300, 132, 140, 86], [600, 150, 128, 96], [900, 130, 112, 100],
        [1200, 168, 160, 156], [1600, 240, 240, 240]], float)
    h = xp.dev(h)
    rgb = X.empty(h.shape + (3,))
    for c in range(3):
        rgb[..., c] = X.interp(h, xp.dev(stops[:, 0]), xp.dev(stops[:, c + 1]))
    hs = hillshade(h, dx)
    land = h >= 0
    shade = X.where(land, 0.35 + 0.85 * hs, 0.85 + 0.15 * hs)
    return xp.host(X.clip(rgb * shade[..., None], 0, 255).astype(np.uint8))

def dbg_crop(h, ocean, prefix):
    n = h.shape[0]
    c0 = n // 2 - 512
    crop = np.where(ocean, -20.0, h)[c0:c0 + 1024, c0:c0 + 1024]
    Image.fromarray(colorize(crop, PX_FINE)).save(prefix + "_crop.png")

def write_png16(path, h, lo, hi):
    img = np.round((h - lo) / (hi - lo) * 65535.0)
    img = np.clip(img, 0, 65535).astype(np.uint16)
    Image.fromarray(img).save(path)
