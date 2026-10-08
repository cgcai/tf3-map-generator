"""Shaded-relief previews and 16-bit PNG output."""
import math

import numpy as np
from PIL import Image

from .common import PX_FINE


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
        [0.0, 196, 190, 150], [1.2, 150, 160, 105], [4, 122, 150, 88], [80, 96, 138, 72],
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
