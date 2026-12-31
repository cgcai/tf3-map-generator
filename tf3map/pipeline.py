"""Backwards-compatible facade re-exporting shared stages and ``generate_ria_coast``.

Shared stages now live in ``tf3map.stages`` and the South China ria coast
pipeline lives in ``tf3map.ria_coast``.
"""
from __future__ import annotations

from .ria_coast import generate_ria_coast
from .stages import (
    export,
    fine_incision,
    finish_water,
    init_run,
    land_floor,
    land_stats,
    raise_relief,
    resample,
    round_crests,
    slope_cap,
    upsample,
    valley_floors,
)

__all__ = [
    "export",
    "fine_incision",
    "finish_water",
    "generate_ria_coast",
    "init_run",
    "land_floor",
    "land_stats",
    "raise_relief",
    "resample",
    "round_crests",
    "slope_cap",
    "upsample",
    "valley_floors",
]
