"""South-East Asian tropical islands theme definition.

A granite main island divided by a continuous ridge (a way round one end),
granite islands and islets on flat aprons, a tilted limestone plateau island,
sand tombolos, sea karst with a lagoon island, coral cays, fringing reefs;
an optional compact volcano (``isl_volcano=1``); no rivers.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any

from ..island_params import ISLAND_OVERRIDES, ISLAND_PARAMS
from .base import Theme


def generate(args: Any, P: dict[str, Any]) -> dict[str, Any]:
    """Run the islands pipeline (imported lazily so the registry stays light)."""
    from ..islands import generate as generate_islands
    return generate_islands(args, P, THEME)


THEME = Theme(
    name="islands",
    title="South-East Asian islands",
    summary=(
        "A granite main island divided by a continuous ridge (steep windward side with pocket bays, "
        "broad leeward plains, a lowland way round one end), granite islands and islets on flat aprons, "
        "a limestone plateau island, sand tombolos, sea karst with a lagoon island, coral cays, fringing "
        "reefs; optional compact volcano (isl_volcano=1); sea on all edges, no rivers."
    ),
    inspiration=(
        "Koh Samui / Koh Phangan",
        "Taiwan's Central Range / Kowloon ridge",
        "Koh Tao / Lamma",
        "Nusa Penida",
        "Koh Nang Yuan / Phi Phi Don",
        "Phang Nga Bay / El Nido / Koh Hong",
        "Ternate / Banda Api / Camiguin (optional volcano)",
    ),
    climates=("tropical",),
    defaults=MappingProxyType({"water": 0.57}),
    params=MappingProxyType(dict(ISLAND_PARAMS, **ISLAND_OVERRIDES)),
    generate=generate,
    game_economy="Tropical",
    town_name_list="Asia",
    placement_economy="tropic",
)
