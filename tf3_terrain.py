#!/usr/bin/env python3
"""
tf3_terrain.py - out-of-band terrain generator for Transport Fever 3.

Produces a 16-bit grayscale PNG heightmap (4 m per pixel) for the TF3 Map
Editor's heightmap import, plus a hillshade preview and the import settings.
The pipeline lives in the tf3map package (see tf3map/pipeline.py).

Usage
  python tf3_terrain.py --seed 7 --size 3585 --out out/mymap
  python tf3_terrain.py --seed 7 --set kd=0.02 n_rivers=2 --debug

Map sizes (square, 4 m/px, TF3 1:1 formats): Small 2049, Medium 2817,
Large 3585, Very Large 4097 (default).
"""
import argparse

from tf3map.params import PARAMS
from tf3map.pipeline import generate


def parse_set(items):
    """--set key=value overrides for PARAMS."""
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        if k not in PARAMS:
            raise SystemExit(f"unknown parameter '{k}'; see tf3map/params.py")
        out[k] = type(PARAMS[k])(float(v))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--size", type=int, default=4097, help="heightmap side in px (4k+1): 4097 = Very Large 1:1 (16.4 km, default), 3585 = Large (14.3 km)")
    ap.add_argument("--water", type=float, default=0.22, help="fraction of the map that is sea")
    ap.add_argument("--drops", type=float, default=0.0,
                    help="extra particle-erosion droplets per pixel after the fine incision (0 = off)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override entries of PARAMS (tf3map/params.py), e.g. --set kd=0.02 n_rivers=2")
    ap.add_argument("--out", default="out/tf3_map", help="output path prefix")
    ap.add_argument("--debug", action="store_true", help="write previews of intermediate stages")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU (same as env TF3_GPU=0)")
    args = ap.parse_args()
    P = dict(PARAMS)
    P.update(parse_set(args.set))
    generate(args, P)


if __name__ == "__main__":
    main()
