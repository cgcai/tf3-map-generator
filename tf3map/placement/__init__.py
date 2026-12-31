"""Geography-driven town and industry placement subpackage for Transport Fever 3."""
from __future__ import annotations

from .cli import build_parser, main
from .economy import INDUSTRIES, TOWN_CARGOS, can_spawn, count_by_tag
from .geometry import FIELD_PLOTS, IND_GEOM, field_plot_water_stats, ind_dry_radius
from .grading import grade_sites
from .industries import Placer, industry_list, orient_industry, place_industries
from .lua_io import lua_text, read_lua
from .routing import Router, mst_checks, prim_mst
from .terrain import Terrain, site_check
from .towns import TownPicker, find_sites, make_towns
from .validate import validate

__all__ = [
    "FIELD_PLOTS",
    "IND_GEOM",
    "INDUSTRIES",
    "TOWN_CARGOS",
    "Placer",
    "Router",
    "Terrain",
    "TownPicker",
    "build_parser",
    "can_spawn",
    "count_by_tag",
    "field_plot_water_stats",
    "find_sites",
    "grade_sites",
    "ind_dry_radius",
    "industry_list",
    "lua_text",
    "main",
    "make_towns",
    "mst_checks",
    "orient_industry",
    "place_industries",
    "prim_mst",
    "read_lua",
    "site_check",
    "validate",
]
