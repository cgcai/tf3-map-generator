"""Geography-driven town and industry placement subpackage for Transport Fever 3."""
from __future__ import annotations

from .cli import build_parser, main
from .economy import INDUSTRIES, TOWN_CARGOS, can_spawn, count_by_tag
from .industries import Placer, industry_list, place_industries
from .lua_io import lua_text, read_lua
from .routing import Router, mst_checks, prim_mst
from .terrain import Terrain, site_check
from .towns import TownPicker, find_sites, make_towns
from .validate import validate

__all__ = [
    "INDUSTRIES",
    "TOWN_CARGOS",
    "Placer",
    "Router",
    "Terrain",
    "TownPicker",
    "build_parser",
    "can_spawn",
    "count_by_tag",
    "find_sites",
    "industry_list",
    "lua_text",
    "main",
    "make_towns",
    "mst_checks",
    "place_industries",
    "prim_mst",
    "read_lua",
    "site_check",
    "validate",
]
