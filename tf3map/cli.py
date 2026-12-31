"""Command-line entry point for ``tf3-terrain`` / ``tf3_terrain.py``.

Produces a 16-bit grayscale PNG heightmap (4 m per pixel) for the TF3 Map
Editor's heightmap import, plus biome masks for the game climate, a
hillshade preview and the import settings.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Any

from .cli_util import parse_kv_overrides
from .climates import get_climate
from .common import UPSAMPLE
from .themes import DEFAULT_THEME, describe_themes, get_theme, theme_params

CLI_DESCRIPTION = (
    "tf3_terrain.py - out-of-band terrain generator for Transport Fever 3.\n\n"
    "Produces a 16-bit grayscale PNG heightmap (4 m per pixel) for the TF3 Map\n"
    "Editor's heightmap import, plus biome masks for the game climate, a\n"
    "hillshade preview and the import settings. The landscape is a theme\n"
    "(tf3map/themes, --list-themes); shared stages live in tf3map/stages.py.\n\n"
    "Map sizes (square, 4 m/px, TF3 1:1 formats): Small 2049, Medium 2817,\n"
    "Large 3585, Very Large 4097 (default)."
)


def parse_set(items: Sequence[str], base: Mapping[str, Any], theme: str) -> dict[str, Any]:
    """Parse ``--set key=value`` overrides of the theme's parameter mapping *base*."""
    hint = f"theme '{theme}'; see tf3map/params.py and the theme's parameter definitions"
    try:
        return parse_kv_overrides(items, base, hint)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    ap = argparse.ArgumentParser(description=CLI_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--theme",
        default=DEFAULT_THEME,
        help=f"landscape theme (default {DEFAULT_THEME}; see --list-themes)",
    )
    ap.add_argument("--list-themes", action="store_true", help="describe the themes and exit")
    ap.add_argument("--climate", default=None, help="game climate of the editor map (default: the theme's first)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--size",
        type=int,
        default=4097,
        help="heightmap side in px (4k+1): 4097 = Very Large 1:1 (16.4 km, default), 3585 = Large (14.3 km)",
    )
    ap.add_argument(
        "--water",
        type=float,
        default=None,
        help="fraction of the map that is sea (default: the theme's)",
    )
    ap.add_argument(
        "--drops",
        type=float,
        default=0.0,
        help="extra particle-erosion droplets per pixel after the fine incision (0 = off)",
    )
    ap.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override the theme's parameters (tf3map/params.py), e.g. --set kd=0.02 n_rivers=2",
    )
    ap.add_argument("--out", default="out/tf3_map", help="output path prefix")
    ap.add_argument("--debug", action="store_true", help="write previews of intermediate stages")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU (same as env TF3_GPU=0)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.list_themes:
        print(describe_themes())
        return 0
    try:
        theme = get_theme(args.theme)
    except ValueError as exc:
        ap.error(str(exc))

    # Apply theme defaults only for options left unset on the command line.
    if args.climate is None:
        args.climate = theme.climates[0]
    for key, val in theme.defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, val)

    if args.size < 1 + UPSAMPLE or (args.size - 1) % UPSAMPLE != 0:
        ap.error(f"--size must be 4k+1 and >= {1 + UPSAMPLE} (e.g. 2049, 3585, 4097), got {args.size}")
    if args.water is not None and not (0.0 < args.water < 1.0):
        ap.error(f"--water must be strictly between 0 and 1, got {args.water}")
    if args.drops < 0.0:
        ap.error(f"--drops must be >= 0, got {args.drops}")
    if args.climate not in theme.climates:
        ap.error(f"theme {theme.name} supports the climate(s) {', '.join(theme.climates)}, not '{args.climate}'")
    try:
        get_climate(args.climate)
    except ValueError as exc:
        ap.error(str(exc))

    P = theme_params(theme)
    P.update(parse_set(args.set, P, theme.name))
    theme.generate(args, P)
    return 0
