"""TF3 Map Editor ``towns_industries`` Lua serialisation and parsing."""
from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .economy import INDUSTRIES, TOWN_CARGOS
from .terrain import Terrain


def lua_text(industries: Sequence[Mapping[str, Any]], towns: Sequence[Mapping[str, Any]]) -> str:
    """Format *industries* and *towns* in the TF3 Map Editor Lua export format (CRLF)."""
    def num(v: float) -> str:
        return f"{v:.6g}"

    L = ["function data()", "return { ", "\t\tindustries = {"]
    for it in industries:
        spec = INDUSTRIES[it["tag"]]
        L += [
            "\t\t\t{ ",
            f"\t\t\t\tangle = {num(it['angle'])},",
            f'\t\t\t\tfileName = "{spec["file"]}",',
            f"\t\t\t\tonWater = {'true' if spec['water'] else 'false'},",
            "\t\t\t\tposition = { ",
            f"\t\t\t\t\tx = {it['x']},",
            f"\t\t\t\t\ty = {it['y']},",
            "\t\t\t\t},",
            f'\t\t\t\ttag = "{it["tag"]}",',
            "\t\t\t},",
        ]
    L += ["\t\t},", "\t\ttowns = {"]
    for t in towns:
        L += ["\t\t\t{ ", "\t\t\t\tlandUse2CargoNeedsCategories = { "]
        for cat in ("com", "ind"):
            L += [f"\t\t\t\t\t{cat} = {{"]
            if cat in t["needs"]:
                L += [f'\t\t\t\t\t\t{{ "{t["needs"][cat]}", 1, }},']
            L += ["\t\t\t\t\t},"]
        name = t["name"].replace("\\", "\\\\").replace('"', '\\"')
        sf = ", ".join(f"{v:g}" for v in t["size"])
        L += [
            "\t\t\t\t},",
            f'\t\t\t\tname = "{name}",',
            "\t\t\t\tposition = { ",
            f"\t\t\t\t\tx = {t['x']},",
            f"\t\t\t\t\ty = {t['y']},",
            "\t\t\t\t},",
            f"\t\t\t\tsizeFactors = {{ {sf}, }},",
            "\t\t\t},",
        ]
    L += ["\t\t},", "\t}", "end"]
    return "\r\n".join(L)


def read_lua(T: Terrain, path: str | os.PathLike[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse towns and industries from a ``towns_industries`` Lua file."""
    with open(path, encoding="utf-8", errors="replace") as f:
        s = f.read()
    ti = s.find("towns =")
    ind_part = s[:ti] if ti >= 0 else s
    town_part = s[ti:] if ti >= 0 else ""

    inds: list[dict[str, Any]] = []
    for m in re.finditer(
        r'angle = (\S+?),\s*fileName = "::/industries/(\w+)/.*?x = (-?[\d.]+),\s*y = (-?[\d.]+)',
        ind_part,
        re.S,
    ):
        x, y = float(m.group(3)), float(m.group(4))
        if m.group(2) in INDUSTRIES:
            inds.append(dict(tag=m.group(2), x=x, y=y, ij=T.cell(x, y), angle=float(m.group(1)), level=0, site=""))

    def _unescape(raw: str) -> str:
        return raw.replace('\\"', '"').replace("\\\\", "\\")

    towns: list[dict[str, Any]] = []
    needs: dict[str, dict[str, str]] = {}    # town name -> {com, ind} start needs (first cargo of each)
    for m in re.finditer(
        r'landUse2CargoNeedsCategories = \{(.*?)\n[ \t]*\},\s*name = "((?:[^"\\]|\\.)*)"',
        town_part,
        re.S,
    ):
        needs[_unescape(m.group(2))] = {
            k: c for k, c in re.findall(r'(com|ind) = \{\s*\{\s*"(\w+)"', m.group(1))
            if c in TOWN_CARGOS
        }
    for m in re.finditer(
        r'name = "((?:[^"\\]|\\.)*)",\s*position = \{\s*x = (-?[\d.]+),\s*y = (-?[\d.]+),.*?'
        r'sizeFactors = \{([^}]*)\}',
        town_part,
        re.S,
    ):
        name = _unescape(m.group(1))
        x, y = float(m.group(2)), float(m.group(3))
        sf = [float(v) for v in m.group(4).replace(",", " ").split()]
        towns.append(dict(
            name=name, x=x, y=y, ij=T.cell(x, y), size=sf or [1, 1, 1], kind="?", note="",
            needs=needs.get(name, {}), coastal=False,
        ))
    return towns, inds
