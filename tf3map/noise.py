"""Noise and small array helpers."""
import math

import numpy as np
from scipy import ndimage

from . import xp


def spectral_noise(n, rng, beta=2.0, lmin=None, lmax=None, pad=1.0, aniso=None):
    """Gaussian fractal noise with power spectrum ~ f^-beta, band-limited to
    wavelengths in [lmin, lmax] pixels. Normalised to mean 0, std 1.
    pad > 1 generates a larger periodic field and crops it (hides tiling).
    aniso = (angle, ratio) stretches features `ratio` times longer along
    `angle` (radians, 0 = +x axis), e.g. for ranges with a structural trend."""
    white = white_noise(n, rng, pad)
    with xp.cpu(not xp.big(white)):      # coarse fields stay on the CPU
        return _shaped(white, n, beta, lmin, lmax, aniso)


@xp.stage
def _shaped(white, n, beta, lmin, lmax, aniso):
    return xp.host(shape_noise(white, n, beta, lmin, lmax, aniso))


def white_noise(n, rng, pad=1.0):
    """The white-noise field that spectral_noise filters (draws from rng)."""
    m = int(math.ceil(n * pad))
    return rng.standard_normal((m, m)).astype(np.float32)


def shape_noise(white, n, beta=2.0, lmin=None, lmax=None, aniso=None):
    """spectral_noise from its white-noise field, on the active backend
    (returns a backend array)."""
    X = xp.np
    m = white.shape[0]
    F = xp.rfft2(xp.dev(white))
    fy = xp.dev(np.fft.fftfreq(m))[:, None]
    fx = xp.dev(np.fft.rfftfreq(m))[None, :]
    if aniso is not None:
        a, ratio = aniso
        fu = fx * math.cos(a) + fy * math.sin(a)      # frequency along the trend
        fv = -fx * math.sin(a) + fy * math.cos(a)
        f = X.sqrt((fu * ratio) ** 2 + fv * fv)
    else:
        f = X.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    amp = f ** (-beta / 2.0)
    if lmax is not None:      # suppress wavelengths longer than lmax
        amp *= 1.0 - X.exp(-(f * lmax) ** 4)
    if lmin is not None:      # suppress wavelengths shorter than lmin
        amp *= X.exp(-(f * lmin) ** 2)
    amp[0, 0] = 0.0
    del f
    out = xp.irfft2(F * amp, s=(m, m))[:n, :n]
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
