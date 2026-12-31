"""Biome masks for the TF3 tropical climate's heightmap import.

The tropical generator has five biomes, ordered from the sea inland:
0 ocean, 1 coast, 2 lowland, 3 hills, 4 interior/mountains. They choose the
tree types (beach vegetation and palms near the coast, rainforest, hill
trees, cliff shrubs), ground materials and industry preferences. The import
takes one grayscale "Biomes" image, whose 0-100% range is split into equal
intervals, one per biome, plus black/white masks for the climate's layers
(Islands, Mountains, Volcano). Biome values are written at the centre of
their interval, which also matches a reading as index +-0.5.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image

from . import xp

N_BIOMES: int = 5
COLORS: np.ndarray = np.array(
    [[40, 80, 140], [222, 205, 140], [130, 180, 90], [40, 120, 50], [130, 110, 95]],
    np.uint8,
)


@xp.stage
def biome_maps(
    h: np.ndarray,
    ocean: np.ndarray,
    mtn: np.ndarray,
    plat: np.ndarray,
    px: float,
    P: Mapping[str, Any],
    volcano: np.ndarray | None = None,
    islands: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Biome index (0-4) and layer masks at game resolution from the final
    heights, sea mask, and upsampled mountain and red-bed zones.

    Optional bool masks: *volcano* sets the volcano layer (else empty), and
    *islands* replaces the islands layer (else all land outside the largest
    landmass).
    """
    X = xp.np
    h, ocean, mtn, plat = (xp.dev(a) for a in (h, ocean, mtn, plat))
    water = h < 0
    gy, gx = X.gradient(xp.gaussian_filter(h, 2.0), px)
    slope = X.hypot(gx, gy)
    d_sea = xp.edt(~ocean) * px
    land = ~water
    # Land outside the largest landmass is island unless the theme gives the
    # layer: the import rescales heights under the mask to 0-80 m by their
    # maximum, so one tall island in it thins the trees on all low islets.
    if islands is None:
        lab, n = xp.label(land)
        islands = X.zeros_like(land)
        if n > 1:
            islands = land & (lab != int(X.argmax(xp.label_sizes(lab, n))) + 1)

    b = X.full(h.shape, 3, np.uint8)                                        # hills: rainforest
    low = (h < P["biome_low_h"]) | ((slope < 0.06) & (h < 2.5 * P["biome_low_h"]))
    b[low] = 2                                                              # lowland, valley floors
    b[(h < P["biome_coast_h"]) & (d_sea < P["biome_coast_d"])] = 1          # coast: beach, palms, mangroves
    b[(mtn > 0.5) | (h > P["biome_mtn_h"])] = 4                             # ranges
    b[water] = 0
    # rock: mountain crags and the red-bed cliffs
    rock = land & (
        ((mtn > 0.4) & (slope > 0.6))
        | (h > P["biome_rock_h"])
        | ((plat > 0.3) & (slope > 1.0))
    )
    return xp.host(b), {
        "islands": np.asarray(xp.host(islands), bool),
        "mountains": xp.host(rock),
        "volcano": np.zeros(b.shape, bool) if volcano is None else np.asarray(volcano, bool),
    }


def write_biomes(
    prefix: str,
    b: np.ndarray,
    layers: Mapping[str, np.ndarray],
    *,
    n_biomes: int = N_BIOMES,
    colors: np.ndarray = COLORS,
    highlight_layer: str | None = "mountains",
) -> None:
    """Write ``<prefix>_biomes.png`` (16-bit) and ``<prefix>_<layer>.png`` (8-bit
    black/white), plus a colour preview of the biomes."""
    v = np.round((2.0 * b.astype(np.float64) + 1.0) / (2.0 * n_biomes) * 65535.0).astype(np.uint16)
    Image.fromarray(v).save(f"{prefix}_biomes.png")
    for name, m in layers.items():
        Image.fromarray(m.astype(np.uint8) * 255).save(f"{prefix}_{name}.png")
    step = max(1, b.shape[0] // 2048)
    prev = colors[b[::step, ::step]].copy()
    if highlight_layer and highlight_layer in layers:
        prev[layers[highlight_layer][::step, ::step]] = [170, 120, 100]
    Image.fromarray(prev).save(f"{prefix}_biomes_preview.png")
