#!/usr/bin/env python3
"""Read-only audit for a TF3 contact-sheet batch or single generated map.

Usage:
  .venv\\Scripts\\python.exe .agents\\skills\\tf3-map\\scripts\\audit_batch.py --sheet out\\sheets\\batch1
  .venv\\Scripts\\python.exe .agents\\skills\\tf3-map\\scripts\\audit_batch.py --map example\\maps\\tulang_naga\\tulang_naga
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:  # pragma: no cover - Pillow is in requirements.txt
    Image = None


def check_volcano_max(prefix: Path) -> str:
    p = Path(f"{prefix}_volcano.png")
    if not p.exists():
        return "-"
    if Image is None:
        return "no-PIL"
    with Image.open(p) as im:
        lo, hi = im.getextrema()
    return f"{lo}..{hi}"


def parse_place_log(prefix: Path) -> dict[str, str]:
    info = {"towns": "-", "inds": "-", "mst": "-", "sea": "-", "issues": "-"}
    log = Path(f"{prefix}_place.log")
    if log.exists():
        txt = log.read_text(encoding="utf-8", errors="replace")
        m_t = re.findall(r"^placed (\d+)/(\d+) towns, (\d+) industries", txt, re.M)
        if m_t:
            info["towns"] = f"{m_t[-1][0]}/{m_t[-1][1]}"
            info["inds"] = m_t[-1][2]
        m_mst = re.findall(r"(\d+)/(\d+) (?:road )?edges pass", txt)
        if m_mst:
            info["mst"] = f"{m_mst[-1][0]}/{m_mst[-1][1]}"
        m_sea = re.findall(r"^\s*sea / ridge links .*: (\d+)$", txt, re.M)
        if m_sea:
            info["sea"] = m_sea[-1]
        flags = []
        no_route = len(re.findall(r"NO ROUTE", txt))
        if no_route:
            flags.append(f"NO_ROUTE={no_route}")
        fails = len(re.findall(r"\bFAIL\b", txt))
        if fails:
            flags.append(f"FAIL={fails}")
        info["issues"] = ",".join(flags) if flags else "ok"
        return info

    lua = Path(f"{prefix}_towns_industries.lua")
    if lua.exists():
        txt = lua.read_text(encoding="utf-8", errors="replace")
        n_towns = len(re.findall(r"\bname\s*=", txt))
        n_inds = len(re.findall(r"\bfileName\s*=", txt))
        info["towns"] = str(n_towns)
        info["inds"] = str(n_inds)
        info["issues"] = "no-log"
    return info


def audit_prefix(label: str, prefix: Path) -> dict[str, str]:
    sp = Path(f"{prefix}_settings.json")
    if not sp.exists():
        return {"label": label, "error": f"missing {sp.name}"}
    meta = json.loads(sp.read_text(encoding="utf-8"))
    imp = meta.get("import_settings", {})
    sl = meta.get("land_slope_share", {})
    pl = parse_place_log(prefix)

    water_bodies = meta.get("water_bodies")
    edge_land = meta.get("edge_land_km2")
    slr = meta.get("sea_level_rise_m")
    ridge = meta.get("ridge", {})
    ridge_lvl = (
        ridge.get("way_round_level", ridge.get("open_level"))
        if isinstance(ridge, dict)
        else None
    )

    return {
        "label": label,
        "theme": str(meta.get("theme", "ria_coast")),
        "size": str(meta.get("size_px", "-")),
        "min_max": f"{imp.get('Minimum Height', '-')}/{imp.get('Maximum Height', '-')}",
        "land%": f"{meta['land_fraction'] * 100:.1f}" if "land_fraction" in meta else "-",
        "<3%": f"{sl['<3%'] * 100:.1f}" if "<3%" in sl else "-",
        ">40%": f"{sl['>40%'] * 100:.1f}" if ">40%" in sl else "-",
        "slr": f"{slr:.1f}" if isinstance(slr, (int, float)) else "-",
        "wb": str(water_bodies) if water_bodies is not None else "-",
        "edge": f"{edge_land:.2f}" if isinstance(edge_land, (int, float)) else "-",
        "ridge": str(ridge_lvl) if ridge_lvl is not None else "-",
        "volc": check_volcano_max(prefix),
        "towns": pl["towns"],
        "inds": pl["inds"],
        "mst": pl["mst"],
        "sea": pl["sea"],
        "issues": pl["issues"],
    }


def print_rows(rows: list[dict[str, str]]) -> None:
    cols = [
        ("label", "Map/Seed"),
        ("theme", "Theme"),
        ("size", "Size"),
        ("min_max", "Min/Max(m)"),
        ("land%", "Land%"),
        ("<3%", "<3%"),
        (">40%", ">40%"),
        ("slr", "SLR"),
        ("wb", "WB"),
        ("edge", "Edge"),
        ("ridge", "Rdg"),
        ("volc", "Volc"),
        ("towns", "Towns"),
        ("inds", "Inds"),
        ("mst", "MST"),
        ("sea", "Sea"),
        ("issues", "Place"),
    ]
    widths = {k: max(len(title), *(len(r.get(k, "-")) for r in rows)) for k, title in cols}
    header = "  ".join(title.ljust(widths[k]) for k, title in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        if "error" in r:
            print(f"{r['label']}: ERROR {r['error']}")
            continue
        print("  ".join(r.get(k, "-").ljust(widths[k]) for k, _ in cols))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--sheet", type=Path, help="contact-sheet batch directory (e.g. out/sheets/batch1)")
    grp.add_argument("--map", type=Path, help="single map prefix (e.g. out/isl/s71)")
    args = ap.parse_args(argv)

    rows: list[dict[str, str]] = []
    if args.sheet is not None:
        if not args.sheet.is_dir():
            print(f"error: directory not found: {args.sheet}", file=sys.stderr)
            return 2
        settings_files = sorted(
            args.sheet.glob("*_settings.json"),
            key=lambda p: (
                int(m.group(1)) if (m := re.match(r"s(\d+)_settings\.json$", p.name)) else 10**9,
                p.name,
            ),
        )
        if not settings_files:
            print(f"error: no *_settings.json files in {args.sheet}", file=sys.stderr)
            return 2
        for sp in settings_files:
            prefix = sp.with_name(sp.name.removesuffix("_settings.json"))
            rows.append(audit_prefix(prefix.name, prefix))
    else:
        rows.append(audit_prefix(args.map.name, args.map))

    print_rows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
