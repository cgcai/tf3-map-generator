"""Terrain suitability rules for each industry archetype, province weights, and chain pull."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from .config import DX, HARBOUR_GAP, RANGE, ZONE_W
from .grid import gauss
from .terrain import Terrain

RuleFn = Callable[[Terrain, Mapping[str, Any], int], np.ndarray]


def rule_paddy(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Paddies: flat lowland and valley floors, best by a river."""
    fmin, h_max, rel = ((0.9, 60, 120), (0.85, 100, 200), (0.8, 200, 1e9), (0.75, 1e9, 1e9))[lv]
    f = T.disk("flat3" if lv == 0 else "flat4", 250)
    ok = (
        T.land & (T.slope < 0.04) & (f >= fmin) & (T.disk("land", 250) >= 0.92) & (T.h < h_max)
        & (T.relief < rel)
    )
    acc_riv = np.exp(-np.maximum(T.d_river - 150, 0) / 1000)
    return np.where(ok, f * np.exp(-T.h / 50) * (0.8 + 0.2 * acc_riv) * T.coastal, -np.inf)


def rule_lowland_field(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Flat lowland (cotton, clay and sand pits); ``wet`` draws it to water."""
    fmin, h_max, rel = ((0.85, 80, 150), (0.8, 150, 250), (0.75, 300, 1e9), (0.7, 1e9, 1e9))[lv]
    f = T.disk("flat4", 250)
    ok = (
        T.land & (T.slope < 0.05) & (f >= fmin) & (T.disk("land", 250) >= 0.92) & (T.h < h_max)
        & (T.relief < rel)
    )
    wet = spec.get("wet", 0.0)
    s = f * np.exp(-T.h / 80) * T.coastal * ((1 - wet) + wet * np.exp(-T.d_water / 600))
    return np.where(ok, s, -np.inf)


def rule_pasture(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Gentle hills and valley margins (3-12 %), lowish, next to a flat."""
    lo, hi, st, h_max, d_flat = (
        (0.03, 0.12, 0.1, 120, 600),
        (0.02, 0.14, 0.15, 200, 1000),
        (0.02, 0.15, 0.2, 400, 2000),
        (0.02, 0.15, 0.25, 1e9, 1e9),
    )[lv]
    ms = T.dry_slope(200)
    ok = (
        T.land & (ms >= lo) & (ms <= hi) & (T.disk("steep25", 150) < st) & (T.h < h_max)
        & (T.d_bigflat < d_flat) & (T.disk("land", 200) >= 0.85)
    )
    return np.where(ok, gauss(ms, 0.07, 0.035) * np.exp(-T.h / 100) * T.coastal, -np.inf)


def rule_hill_forest(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Wooded hillside (12-60 % around) with a reasonably flat core, reachable."""
    lo, hi, cmax, top, d_flat = (
        (0.12, 0.6, 0.15, 0.7, 1500),
        (0.08, 0.65, 0.2, 0.8, 2500),
        (0.06, 0.7, 0.24, 0.9, 4000),
        (0.06, 0.7, 0.24, 1.0, 1e9),
    )[lv]
    ms, core = T.dry_slope(400), T.disk("slope", 80)
    h_top = min(600.0 if lv == 0 else 1e9, top * float(T.h.max()))
    ok = (
        T.land & (ms >= lo) & (ms <= hi) & (core <= cmax) & (T.h >= 15) & (T.h <= h_top)
        & (T.d_bigflat <= d_flat)
    )
    s = gauss(ms, 0.28, 0.15) * gauss(T.d_bigflat, 600, 700 * (1 + lv)) * np.clip((T.h - 30) / 100, 0.1, 1)
    return np.where(ok, s, -np.inf)


def rule_plantation(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Rubber on gentle-moderate low hills (5-25 %), flat core, reachable."""
    lo, hi, cmax, h_max, d_flat = (
        (0.05, 0.25, 0.10, 250, 1000),
        (0.04, 0.28, 0.12, 400, 2000),
        (0.03, 0.3, 0.14, 1e9, 4000),
        (0.03, 0.3, 0.14, 1e9, 1e9),
    )[lv]
    ms, core = T.dry_slope(300), T.disk("slope", 80)
    ok = (
        T.land & (ms >= lo) & (ms <= hi) & (core <= cmax) & (T.h >= 10) & (T.h <= h_max)
        & (T.d_bigflat <= d_flat)
    )
    return np.where(ok, gauss(ms, 0.12, 0.07) * np.exp(-T.h / 200), -np.inf)


def rule_hill_pad(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Mines, quarries, oil wells: a flat pad at the foot of real hills."""
    rel, pmax, top, d_flat = (
        (100, 0.08, 0.5, 1200),
        (60, 0.09, 0.7, 2500),
        (30, 0.095, 0.85, 5000),
        (0, 0.095, 1.0, 1e9),
    )[lv]
    pad = T.dry_slope(150)
    h_top = min(450.0 if lv == 0 else 1e9, top * float(T.h.max()))
    ok = (
        T.land & (T.slope < 0.1) & (pad <= pmax) & (T.relief >= rel) & (T.h >= 10) & (T.h <= h_top)
        & (T.d_bigflat <= d_flat) & (T.disk("land", 150) >= 0.92)
    )
    inland = spec.get("inland", 0.0)
    s = (
        np.clip(T.relief / 300, 0.05, 1) * (1.2 - pad / 0.1) * np.exp(-T.d_bigflat / 1500)
        * ((1 - inland) + inland * np.clip(T.d_sea / 8000, 0.1, 1) * np.where(T.zone == RANGE, 1.5, 1.0))
    )
    return np.where(ok, s, -np.inf)


def rule_coastal_plant(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Refinery: flat, low coastal plain with ship access."""
    fmin, h_max, d_max, rel = (
        (0.85, 15, 800, 80),
        (0.8, 30, 1000, 150),
        (0.75, 60, 1000, 1e9),
        (0.7, 100, 2500, 1e9),
    )[lv]
    f = T.disk("flat3" if lv == 0 else "flat4", 300)
    d_acc = np.minimum(T.d_sea, T.d_harbour) if lv < 3 else np.minimum(T.d_sea, T.d_mouth)
    ok = (
        T.land & (T.slope < 0.04) & (f >= fmin) & (T.disk("land", 300) >= 0.87) & (T.h < h_max)
        & (d_acc <= d_max) & (T.relief < rel)
    )
    shelter = 0.5 + 0.5 * np.clip(T.disk("land", 2000) / 0.6, 0, 1)
    s = f * np.exp(-d_acc / 800) * np.exp(-T.h / 40) * shelter
    return np.where(ok, s, -np.inf)


def rule_processing(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Factories: flat land on a transport corridor; ``wet`` draws to water."""
    fmin, h_max, rel = ((0.85, 120, 200), (0.8, 250, 350), (0.75, 1e9, 1e9), (0.7, 1e9, 1e9))[lv]
    f = T.disk("flat4", 250)
    ok = (
        T.land & (T.slope < 0.05) & (f >= fmin) & (T.disk("land", 250) >= 0.92) & (T.h < h_max)
        & (T.relief < rel) & (T.rise < 60)
    )
    corridor = np.maximum(
        np.maximum(np.exp(-np.maximum(T.d_sea - 300, 0) / 2000), np.exp(-np.maximum(T.d_river - 150, 0) / 1000)),
        T.disk("flat4", 2000),
    )
    wet = spec.get("wet", 0.0)
    s = f * (0.4 + 0.6 * corridor) * np.exp(-T.h / 150) * ((1 - wet) + wet * np.exp(-T.d_water / 800))
    return np.where(ok, s, -np.inf)


def water_ok(T: Terrain, spec: Mapping[str, Any], edge: float) -> np.ndarray:
    """Open-water mask with clearance to shore, map edge, and deep harbours."""
    return (
        T.sea & (T.hmax < -0.5) & (T.d_land >= spec["clear"] + DX) & (T.d_edge >= edge)
        & (T.d_harbour >= HARBOUR_GAP)
    )


def rule_offshore(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Oil platform: the deepest open water (rank of depth; top half first)."""
    rmin, edge = ((0.5, 1200), (0.3, 800), (0.1, 500), (0.0, 300))[lv]
    ok = water_ok(T, spec, edge) & (T.depth_rank >= rmin)
    return np.where(ok, 0.05 + T.depth_rank ** 3, -np.inf)


def rule_fishing(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Fishing grounds: moderate depth (middle ranks) in the sea and bays."""
    lo, hi, edge = ((0.1, 0.85, 500), (0.0, 0.95, 400), (0.0, 1.0, 300), (0.0, 1.0, 300))[lv]
    ok = water_ok(T, spec, edge) & (T.depth_rank >= lo) & (T.depth_rank <= hi)
    return np.where(ok, (0.1 + gauss(T.depth_rank, 0.45, 0.25)) * (0.3 + T.disk("land", 1500)), -np.inf)


def rule_shallows(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Sand dredger: shallow-moderate water (low ranks), best off a river mouth."""
    hi, edge = ((0.6, 500), (0.8, 400), (1.0, 300), (1.0, 300))[lv]
    ok = water_ok(T, spec, edge) & (T.depth_rank <= hi)
    return np.where(ok, (0.1 + gauss(T.depth_rank, 0.25, 0.2)) * (0.2 + np.exp(-T.d_mouth / 1500)), -np.inf)


def rule_island_pad(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Islands theme, an islet's last resort: any pad passing the hill-pad footprint."""
    pad = T.dry_slope(150)
    ok = T.land & (pad <= 0.095) & (T.disk("land", 150) >= 0.92)
    return np.where(ok, 1.2 - pad / 0.1, -np.inf)


def rule_plateau(T: Terrain, spec: Mapping[str, Any], lv: int) -> np.ndarray:
    """Plateau or block top: a gentle pad (<= 9 % over 150 m), well above the lowland."""
    ms = T.dry_slope(150)
    ok = T.plateau & (ms <= 0.09) & (T.disk("land", 150) >= 0.97)
    s = (1.1 - ms / 0.1) * gauss(T.rise, 150, 150) * (0.5 + T.disk("flat4", 600))
    return np.where(ok, s, -np.inf)


RULES: dict[str, RuleFn] = {
    "paddy": rule_paddy,
    "lowland_field": rule_lowland_field,
    "pasture": rule_pasture,
    "hill_forest": rule_hill_forest,
    "plantation": rule_plantation,
    "hill_pad": rule_hill_pad,
    "coastal_plant": rule_coastal_plant,
    "processing": rule_processing,
    "offshore": rule_offshore,
    "fishing": rule_fishing,
    "shallows": rule_shallows,
    "island_pad": rule_island_pad,
    "plateau": rule_plateau,
}


def zone_weight(T: Terrain, rule: str) -> np.ndarray | float:
    """Province suitability multiplier map for *rule*."""
    w = ZONE_W.get(rule)
    if w is None:
        return 1.0
    out = np.zeros(T.h.shape)
    for z, v in w.items():
        out[T.zone == z] = v
    return out


def chain_w(L: np.ndarray | float) -> np.ndarray | float:
    """Pull of an input at route cost *L* (m)."""
    return 0.03 * np.exp(-np.maximum(L - 9000.0, 0) / 4000.0) + np.exp(-(np.maximum(L - 3000.0, 0) / 3000.0) ** 2)
