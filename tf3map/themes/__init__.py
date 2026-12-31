"""Themes: the kinds of landscape the generator can make (``--theme NAME``).

A theme is a recipe: its own ``generate(args, P)`` built from the shared
stages in ``tf3map/stages.py`` (``raise_relief``, ``valley_floors``,
``fine_incision``, ``slope_cap``, ``export``), its CLI defaults (e.g. sea
share), its parameter overrides on top of ``tf3map/params.py``, and the game
climates it can make biome masks for (``tf3map/climates.py``).

Adding a theme: write ``tf3map/themes/<name>.py`` with a module-level
``THEME = Theme(...)`` (import its heavy pipeline inside ``generate`` so this
registry stays cheap to import for CLI tools) and register it in ``THEMES``.
"""
from __future__ import annotations

from ..params import PARAMS
from . import islands, ria_coast
from .base import Theme, theme_params

THEMES: dict[str, Theme] = {t.name: t for t in (ria_coast.THEME, islands.THEME)}
DEFAULT_THEME: str = "ria_coast"

__all__ = ["DEFAULT_THEME", "THEMES", "Theme", "describe_themes", "get_theme", "theme_params"]


def get_theme(name: str) -> Theme:
    """Return the theme named *name*, or raise ``ValueError`` listing valid names."""
    if name not in THEMES:
        raise ValueError(f"unknown theme '{name}'; valid themes: {', '.join(THEMES)} (see --list-themes)")
    return THEMES[name]


def describe_themes() -> str:
    """Format a human-readable summary of all registered themes (for ``--list-themes``)."""
    out: list[str] = []
    for t in THEMES.values():
        water = t.defaults.get("water")
        clim = ", ".join(
            c + (" (default)" if i == 0 and len(t.climates) > 1 else "")
            for i, c in enumerate(t.climates)
        )
        out += [
            f"{t.name}{' (default)' if t.name == DEFAULT_THEME else ''}: {t.title}",
            f"    {t.summary}",
            f"    climates: {clim}" + (f"; sea {water * 100:.0f}% of the map" if water is not None else ""),
            f"    inspiration: {'; '.join(t.inspiration)}",
        ]
        over = {k: v for k, v in t.params.items() if k in PARAMS}
        own = len(t.params) - len(over)
        if over:
            out.append(f"    overrides: {', '.join(f'{k}={v}' for k, v in over.items())}")
        if own:
            out.append(f"    + {own} parameters of its own (--set key=value; see the theme's module)")
        out.append("")
    return "\n".join(out).rstrip()
