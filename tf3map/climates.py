"""Game climates: what the Biomes tab of the TF3 Map Editor imports for each.

The climate is picked when the editor map is created and cannot be changed
later. Every climate has five biomes (one grayscale image, index 0-4) and
its own set of layers (black/white masks); they choose trees, ground
materials and industry preferences. A theme lists the climates it can
make biome masks for (Theme.climates); --climate picks one of them.
The game's import generator runs from the Biomes tab only when a biome
image is supplied and derives no biomes from the terrain itself: a climate
without a mask writer (maps = None) leaves the editor map's original
biomes, which do not match our terrain.

Adding a climate (temperate, dry, subarctic): its biomes and layers are the
`biomes` and `layers` tables of the game's
out/game_files/base/content/climates/climates/<name>/<name>.clima.lua
(tools/extract_game_files.py), and what each biome means is in <name>.gen.lua
and <name>_clima.tree.lua. Layers there: temperate mountains, rivers; dry
coast_hills, mesas, monument_valley, mountains, rivers; subarctic lakes,
mountains, swamps. Write a `maps` function like `_tropical_maps` (biome
index as uint8 plus a {layer: bool mask} dict with every layer), register
it in CLIMATES with `write_biomes` (the image format is shared), and add the
climate to the themes that support it.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .biomes import biome_maps, write_biomes


@dataclass(frozen=True)
class Climate:
    name: str                   # CLI name, e.g. "tropical"
    title: str                  # as the editor shows it, e.g. "Tropical"
    biomes: tuple               # biome names in index order (0-4)
    layers: tuple               # layer mask names (file suffixes)
    maps: Optional[Callable]    # maps(h, ocean, fields, px, P) -> (biome index, {layer: mask}); None: no masks
    write: Optional[Callable]   # write(prefix, biome index, layers)


def _tropical_maps(h, ocean, fields, px, P):
    """Tropical biomes from the 4 m fields: "mtn" (range) and "plat" (red
    beds / karst: cliffs are rock) zones, zero if absent, and optional bool
    masks "volcano" (else the volcano layer is empty) and "islands" (else
    all land outside the largest landmass)."""
    zero = np.zeros(h.shape, np.float32)
    return biome_maps(h, ocean, fields.get("mtn", zero), fields.get("plat", zero), px, P,
                      volcano=fields.get("volcano"), islands=fields.get("islands"))


CLIMATES = {c.name: c for c in (
    Climate("tropical", "Tropical", ("ocean", "coast", "lowland", "hills", "interior"),
            ("islands", "mountains", "volcano"), _tropical_maps, write_biomes),
)}


def get_climate(name):
    """The registered climate called `name` (ValueError listing the valid ones)."""
    if name not in CLIMATES:
        raise ValueError(f"unknown climate '{name}'; registered: {', '.join(CLIMATES)}")
    return CLIMATES[name]
