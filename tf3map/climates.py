"""Game climates: what the Biomes tab of the TF3 Map Editor imports for each.

The climate is picked when the editor map is created and cannot be changed
later. Every climate has five biomes (one grayscale image, index 0-4) and
its own set of layers (black/white masks); they choose trees, ground
materials and industry preferences. A theme lists the climates it can
make biome masks for (``Theme.climates``); ``--climate`` picks one of them.

This module keeps NumPy/SciPy/PIL imports lazy inside its map/write helpers
so lightweight CLI commands (``--list-themes``, ``package_map.py``) load
instantly.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Climate:
    name: str                                    # CLI name, e.g. "tropical"
    title: str                                   # as the editor shows it, e.g. "Tropical"
    biomes: tuple[str, ...]                      # biome names in index order (0-4)
    layers: tuple[str, ...]                      # layer mask names (file suffixes)
    maps: Callable[..., tuple[Any, dict[str, Any]]] | None   # None: no biome masks
    write: Callable[..., None] | None            # write(prefix, biome index, layers)


def _tropical_maps(h: Any, ocean: Any, fields: Mapping[str, Any], px: float, P: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Tropical biomes from the 4 m fields: ``mtn`` and ``plat`` zones (zero if
    absent), plus optional bool masks ``volcano`` and ``islands``."""
    import numpy as np
    from .biomes import biome_maps

    mtn = fields.get("mtn")
    plat = fields.get("plat")
    if mtn is None or plat is None:
        zero = np.zeros(h.shape, np.float32)
        if mtn is None:
            mtn = zero
        if plat is None:
            plat = zero
    return biome_maps(
        h,
        ocean,
        mtn,
        plat,
        px,
        P,
        volcano=fields.get("volcano"),
        islands=fields.get("islands"),
    )


def _write_biomes(prefix: str, b: Any, layers: Mapping[str, Any]) -> None:
    """Lazy wrapper around ``tf3map.biomes.write_biomes``."""
    from .biomes import write_biomes
    write_biomes(prefix, b, layers)


CLIMATES: dict[str, Climate] = {
    c.name: c
    for c in (
        Climate(
            "tropical",
            "Tropical",
            ("ocean", "coast", "lowland", "hills", "interior"),
            ("islands", "mountains", "volcano"),
            _tropical_maps,
            _write_biomes,
        ),
    )
}


def get_climate(name: str) -> Climate:
    """Return the registered climate named *name*, or raise ``ValueError``."""
    if name not in CLIMATES:
        raise ValueError(f"unknown climate '{name}'; registered: {', '.join(CLIMATES)}")
    return CLIMATES[name]
