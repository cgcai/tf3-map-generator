"""Theme specification dataclass and parameter-merging helper.

Kept separate from ``tf3map.themes.__init__`` so theme implementations and
export stages can import ``Theme`` and ``theme_params`` without any circular
dependency on the theme registry.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..params import PARAMS


@dataclass(frozen=True)
class Theme:
    name: str                       # CLI name, e.g. "ria_coast"
    title: str                      # "South China ria coast"
    summary: str                    # one line
    inspiration: tuple[str, ...]    # real places it is modelled on
    climates: tuple[str, ...]       # supported game climates (tf3map/climates.py), first = default
    defaults: Mapping[str, Any]     # CLI defaults for options left unset, e.g. {"water": 0.22}
    params: Mapping[str, Any]       # overrides of / additions to tf3map.params.PARAMS
    generate: Callable[..., dict[str, Any]]  # generate(args, P) -> stats dict; writes all outputs
    game_economy: str = "Tropical"  # TF3 Map Editor economy label
    town_name_list: str = "Asia"    # TF3 Map Editor suggested town name list
    placement_economy: str = "tropic"  # placement tool economy key ("all" or "tropic")


def theme_params(theme: Theme) -> dict[str, Any]:
    """Return a mutable copy of the theme's full parameter set."""
    return dict(PARAMS, **theme.params)
