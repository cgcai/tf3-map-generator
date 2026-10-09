"""Landforms that are added to the evolved terrain rather than evolved."""
import numpy as np
from scipy import ndimage

from .noise import smoothstep


def danxia(h, zone, ocean, dx, P):
    """Caprock mesas on red sandstone (Danxia landform). Inside `zone`
    (0..1), ground above a local cap level is lifted by danxia_cliff and its
    relief compressed to danxia_top, so hills become flat-topped mesas and
    buttes with sheer walls; ground below the cap stays as gorge and valley
    floors. The cap level follows the smoothed local terrain, so mesas form
    on every interfluve, not only on the highest ground."""
    w = np.where(ocean, 0.0, zone)
    if w.max() <= 0:
        return h
    sig = 800.0 / dx
    mean = ndimage.gaussian_filter(h, sig)
    relief = np.sqrt(np.maximum(ndimage.gaussian_filter(h * h, sig) - mean * mean, 1.0))
    cap = mean + P["danxia_cap"] * relief
    d = 2.0                                     # vertical width of the cap edge (m)
    t = smoothstep(cap, cap + d, h)
    top = cap + P["danxia_top"] * np.maximum(h - cap, 0.0)
    mesa = h + t * (top + P["danxia_cliff"] - h)
    return h + w * (mesa - h)
