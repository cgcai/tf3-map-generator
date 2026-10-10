"""Themes: the kinds of landscape the generator can make (--theme NAME).

A theme is a recipe: its own generate(args, P), built from the shared
stages in tf3map/pipeline.py (raise_relief, valley_floors, fine_incision,
slope_cap, export), its CLI defaults (e.g. the sea share), its parameter
overrides on top of tf3map/params.py, and the game climates it can make
biome masks for (tf3map/climates.py).

Adding a theme: write tf3map/themes/<name>.py with a module-level
THEME = Theme(...) (import its pipeline inside generate, so this registry
stays cheap to import for the tools) and add the module to the import and
to THEMES below.
"""
from dataclasses import dataclass
from typing import Callable

from ..params import PARAMS


@dataclass(frozen=True)
class Theme:
    name: str               # CLI name, e.g. "ria_coast"
    title: str              # "South China ria coast"
    summary: str            # one line
    inspiration: tuple      # real places it is modelled on
    climates: tuple         # supported game climates (tf3map/climates.py), first = default
    defaults: dict          # CLI defaults for options left unset, e.g. {"water": 0.22}
    params: dict            # overrides of / additions to tf3map.params.PARAMS
    generate: Callable      # generate(args, P) -> stats dict; writes all outputs


# the theme modules import Theme from here, so they come after it
from . import ria_coast  # noqa: E402
from . import islands  # noqa: E402

THEMES = {t.name: t for t in (ria_coast.THEME, islands.THEME)}
DEFAULT_THEME = "ria_coast"


def get_theme(name):
    """The theme called `name` (ValueError listing the valid names)."""
    if name not in THEMES:
        raise ValueError(f"unknown theme '{name}'; valid themes: {', '.join(THEMES)} (see --list-themes)")
    return THEMES[name]


def theme_params(theme):
    """The theme's full parameter set: PARAMS with its overrides and additions."""
    return dict(PARAMS, **theme.params)


def describe_themes():
    """Human-readable list of the themes (for --list-themes)."""
    out = []
    for t in THEMES.values():
        water = t.defaults.get("water")
        clim = ", ".join(c + (" (default)" if i == 0 and len(t.climates) > 1 else "") for i, c in enumerate(t.climates))
        out += [f"{t.name}{' (default)' if t.name == DEFAULT_THEME else ''}: {t.title}",
                f"    {t.summary}",
                f"    climates: {clim}" + (f"; sea {water * 100:.0f}% of the map" if water is not None else ""),
                f"    inspiration: {'; '.join(t.inspiration)}"]
        over = {k: v for k, v in t.params.items() if k in PARAMS}
        own = len(t.params) - len(over)
        if over:
            out.append(f"    overrides: {', '.join(f'{k}={v}' for k, v in over.items())}")
        if own:
            out.append(f"    + {own} parameters of its own (--set key=value; see the theme's module)")
        out.append("")
    return "\n".join(out).rstrip()
