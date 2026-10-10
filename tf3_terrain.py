#!/usr/bin/env python3
"""
tf3_terrain.py - out-of-band terrain generator for Transport Fever 3.

Produces a 16-bit grayscale PNG heightmap (4 m per pixel) for the TF3 Map
Editor's heightmap import, plus biome masks for the game climate, a
hillshade preview and the import settings. The landscape is a theme
(tf3map/themes, --list-themes); the shared stages live in tf3map/pipeline.py.

Usage
  python tf3_terrain.py --seed 7 --size 3585 --out out/mymap
  python tf3_terrain.py --seed 7 --set kd=0.02 n_rivers=2 --debug
  python tf3_terrain.py --list-themes
  python tf3_terrain.py --theme ria_coast --climate tropical --seed 17

Map sizes (square, 4 m/px, TF3 1:1 formats): Small 2049, Medium 2817,
Large 3585, Very Large 4097 (default).
"""
import argparse

from tf3map.climates import get_climate
from tf3map.themes import DEFAULT_THEME, describe_themes, get_theme, theme_params


def parse_set(items, base, theme):
    """--set key=value overrides of the theme's parameters `base`."""
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        if k not in base:
            raise SystemExit(f"unknown parameter '{k}' for theme {theme}; see tf3map/params.py "
                             f"and tf3map/themes/{theme}.py")
        out[k] = type(base[k])(float(v))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", default=DEFAULT_THEME, help=f"landscape theme (default {DEFAULT_THEME}; see --list-themes)")
    ap.add_argument("--list-themes", action="store_true", help="describe the themes and exit")
    ap.add_argument("--climate", help="game climate of the editor map (default: the theme's first)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--size", type=int, default=4097, help="heightmap side in px (4k+1): 4097 = Very Large 1:1 (16.4 km, default), 3585 = Large (14.3 km)")
    ap.add_argument("--water", type=float, default=None, help="fraction of the map that is sea (default: the theme's)")
    ap.add_argument("--drops", type=float, default=0.0,
                    help="extra particle-erosion droplets per pixel after the fine incision (0 = off)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override the theme's parameters (tf3map/params.py), e.g. --set kd=0.02 n_rivers=2")
    ap.add_argument("--out", default="out/tf3_map", help="output path prefix")
    ap.add_argument("--debug", action="store_true", help="write previews of intermediate stages")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU (same as env TF3_GPU=0)")
    args = ap.parse_args()
    if args.list_themes:
        print(describe_themes())
        return
    try:
        theme = get_theme(args.theme)
    except ValueError as e:
        ap.error(str(e))
    # the theme's defaults (and default climate) for the options left unset
    ap.set_defaults(climate=theme.climates[0], **theme.defaults)
    args = ap.parse_args()
    if args.climate not in theme.climates:
        ap.error(f"theme {theme.name} supports the climate(s) {', '.join(theme.climates)}, not '{args.climate}'")
    try:
        get_climate(args.climate)
    except ValueError as e:
        ap.error(str(e))
    P = theme_params(theme)
    P.update(parse_set(args.set, P, theme.name))
    theme.generate(args, P)


if __name__ == "__main__":
    main()
