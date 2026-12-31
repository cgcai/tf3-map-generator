"""The South China ria coast: eastern Guangdong / southern Fujian.

Its pipeline lives in ``tf3map/ria_coast.py`` (``generate_ria_coast``).
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any

from .base import Theme


def generate(args: Any, P: dict[str, Any]) -> dict[str, Any]:
    """Run the ria coast pipeline (imported lazily so the registry stays light)."""
    from ..ria_coast import generate_ria_coast
    return generate_ria_coast(args, P, THEME)


THEME = Theme(
    name="ria_coast",
    title="South China ria coast",
    summary=(
        "Ria bays and granite islands, a delta, paddy valleys between steep gullied hills, one range "
        "with passes, Danxia mesas, tower karst and karst islands; open sea on one edge."
    ),
    inspiration=(
        "Shantou / Han River delta",
        "Xiamen",
        "Hong Kong",
        "Guilin / Li River",
        "Danxiashan",
        "Ha Long Bay",
    ),
    climates=("tropical",),
    defaults=MappingProxyType({"water": 0.22}),
    params=MappingProxyType({}),
    generate=generate,
    game_economy="All industries",
    town_name_list="China",
    placement_economy="all",
)
