"""TF3 industry footprint, road entrance, cross-street, and field-plot geometry."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from tf3map.common import PX_FINE

# Exact per-industry footprint & street entrance geometry extracted from TF3's
# base/content/industries/*.zip (<tag>.script.lua). Under TF3's mat4.rotZ(angle)
# (x' = x cos a - y sin a, y' = x sin a + y cos a), EVERY land industry has:
#   - `eq`: (x_min, x_max, y_min, y_max) of its flat `meshes.equal` pad (m)
#   - `ent`: (x_ent, y_ent) outer snap node of `curves.street` (exits local -Y)
#   - `cross_x`: (cx_min, cx_max) span of `street_cross_01/02` at y = y_ent
#   - `zero_skirt`: True when `mesh_greater`/`mesh_less` has a 0 m skirt
#     (`forest` only -> cuts literal 90-degree vertical cliffs on slopes!)
# Water industries have `dock` (output terminal xy) and `runway` (ship axis).
IND_GEOM: dict[str, dict[str, Any]] = {
    "brewery": dict(eq=(-69.3, 70.5, -62.1, 77.6), ent=(-26.8, -73.1), cross_x=(-69.3, 70.5)),
    "bricks_works": dict(eq=(-66.9, 70.0, -88.8, 53.7), ent=(16.2, -100.0), cross_x=(-50.0, 50.0)),
    "cement_plant": dict(eq=(-59.4, 56.8, -100.1, 96.0), ent=(40.0, -112.0), cross_x=(-59.2, 56.8)),
    "chemical_plant": dict(eq=(-141.8, 45.0, -58.1, 113.5), ent=(2.8, -68.8), cross_x=(-140.8, 43.0)),
    "clay_pit": dict(eq=(-116.2, 99.2, -100.0, 51.5), ent=(23.0, -111.0), cross_x=(-157.8, 115.5)),
    "coal_mine": dict(eq=(-112.4, 157.8, -129.9, 103.1), ent=(28.7, -141.7), cross_x=(-70.5, 72.4)),
    "cotton_farm": dict(eq=(-60.0, 60.0, -80.0, 60.0), ent=(-5.7, -90.5), cross_x=(-60.0, 60.0)),
    "farm": dict(eq=(-60.0, 60.0, -90.0, 90.0), ent=(26.2, -100.5), cross_x=(-60.0, 60.0)),
    "fishing_grounds": dict(water=True, dock=(0.0, 25.0), runway=(1.0, 0.0)),
    "food_factory": dict(eq=(-99.7, 72.8, -36.7, 94.3), ent=(31.1, -48.2), cross_x=(-99.1, 60.2)),
    "forest": dict(eq=(-70.0, 60.0, -60.0, 60.0), ent=(12.1, -70.5), cross_x=(-70.0, 60.0), zero_skirt=True),
    "furniture_factory": dict(eq=(-68.9, 59.8, -71.0, 63.7), ent=(-25.4, -82.0), cross_x=(-68.9, 59.8)),
    "glass_works": dict(eq=(-108.4, 95.1, -69.9, 72.9), ent=(-55.3, -80.9), cross_x=(-108.4, 30.6)),
    "iron_ore_mine": dict(eq=(-95.6, 75.8, -130.5, 37.0), ent=(26.7, -141.0), cross_x=(-132.2, 101.3)),
    "livestock_farm": dict(eq=(-81.1, 68.9, -60.0, 60.0), ent=(10.9, -72.5), cross_x=(-81.2, 68.8)),
    "machine_factory": dict(eq=(-90.7, 75.1, -80.0, 66.5), ent=(16.3, -91.0), cross_x=(-90.7, 74.9)),
    "oil_platform": dict(water=True, dock=(-67.5, 0.0), runway=(0.0, 1.0)),
    "oil_refinery": dict(eq=(-111.4, 107.6, -101.9, 65.7), ent=(33.8, -112.4), cross_x=(-110.0, 65.2)),
    "oil_well": dict(eq=(-86.9, 146.7, -65.5, 88.0), ent=(-63.0, -76.6), cross_x=(-86.9, 47.0)),
    "paper_mill": dict(eq=(-107.3, 102.1, -55.0, 85.5), ent=(-36.7, -66.0), cross_x=(-107.3, 67.4)),
    "printing_press": dict(eq=(-62.8, 53.5, -59.3, 63.6), ent=(-52.0, -70.3), cross_x=(-62.8, 53.5)),
    "quarry": dict(eq=(-118.3, 94.6, -82.8, 85.1), ent=(-31.9, -94.0), cross_x=(-72.4, 123.9)),
    "rubber_farm": dict(eq=(-90.0, 90.0, -50.0, 50.0), ent=(66.8, -61.3), cross_x=(-90.0, 90.0)),
    "sand_excavator": dict(water=True, dock=(52.5, 0.0), runway=(0.0, 1.0)),
    "sand_pit": dict(eq=(-100.9, 92.5, -100.0, 66.1), ent=(49.2, -111.0), cross_x=(-102.4, 106.6)),
    "saw_mill": dict(eq=(-90.0, 128.0, -35.0, 67.5), ent=(48.0, -46.9), cross_x=(5.0, 128.0)),
    "steel_mill": dict(eq=(-144.1, 106.7, -71.5, 57.3), ent=(1.9, -83.0), cross_x=(-100.1, 106.7)),
    "textile_factory": dict(eq=(-88.8, 74.4, -83.0, 76.4), ent=(37.2, -93.5), cross_x=(-50.0, 74.9)),
    "tire_factory": dict(eq=(-141.0, 53.4, -69.8, 48.4), ent=(-12.4, -80.8), cross_x=(-121.0, 20.4)),
    "tool_factory": dict(eq=(-88.1, 43.8, -50.1, 77.8), ent=(-79.4, -61.6), cross_x=(-98.1, 43.8)),
    "vehicle_factory": dict(eq=(-97.8, 125.6, -49.7, 88.2), ent=(46.9, -60.5), cross_x=(-97.8, 77.0)),
    "weaving_mill": dict(eq=(-100.3, 54.2, -55.3, 52.3), ent=(-65.9, -66.3), cross_x=(-100.3, 50.1)),
}

FIELD_TAGS: frozenset[str] = frozenset({
    "farm", "livestock_farm", "cotton_farm", "rubber_farm", "forest",
    "clay_pit", "sand_pit", "quarry", "coal_mine", "iron_ore_mine", "oil_well",
})

# Exact fieldConfig.fields plot rectangles (px, py, sx, sy) extracted from TF3's
# base/content/industries/*.zip (<tag>.con.lua). In-game, plots can extend up to
# 277-314 m from the industry centre; checking every plot's 3x3 grid (corners +
# edges + centre) at 4 m resolution guarantees zero outer field edges underwater.
FIELD_PLOTS: dict[str, tuple[tuple[int, int, int, int], ...]] = {
    "farm": (
        (120, 150, 120, 120), (-120, 90, 120, 120), (180, 30, 120, 120), (60, -170, 120, 120),
        (30, 180, 60, 60), (90, 60, 60, 60), (-90, -60, 60, 60), (150, -60, 60, 60),
        (-90, -200, 60, 60), (-210, 30, 60, 120), (90, -30, 60, 120), (-150, -170, 60, 120),
        (150, -170, 60, 120), (-30, -230, 60, 120), (-60, 180, 120, 60), (0, 120, 120, 60),
        (-120, 0, 120, 60), (-180, -60, 120, 60), (-60, -140, 120, 60), (60, -260, 120, 60),
    ),
    "livestock_farm": (
        (-110, 120, 120, 120), (130, 60, 120, 120), (-110, -140, 120, 120), (10, -140, 120, 120),
        (-80, 210, 60, 60), (-200, 90, 60, 60), (40, -230, 60, 60), (100, -110, 60, 60),
        (-20, 180, 60, 120), (160, 180, 60, 120), (220, 0, 60, 120), (160, -140, 60, 120),
        (100, -200, 60, 120), (70, 210, 120, 60), (70, 150, 120, 60), (10, 90, 120, 60),
        (-140, 30, 120, 60), (-140, -30, 120, 60), (130, -30, 120, 60), (-50, -230, 120, 60),
    ),
    "forest": (
        (40, 180, 60, 80), (100, 180, 60, 80), (-160, -20, 60, 80), (-100, -20, 60, 80),
        (90, -120, 60, 80), (-90, -180, 60, 80), (50, -200, 60, 80), (-50, 140, 120, 80),
        (70, 100, 120, 80), (-130, 60, 120, 80), (0, -120, 120, 80), (170, 120, 80, 120),
        (100, 0, 80, 120), (-30, 70, 80, 60), (180, 30, 80, 60), (180, -30, 80, 60),
        (-100, -110, 80, 60), (160, -130, 80, 60), (-20, -190, 80, 60), (120, -190, 80, 60),
    ),
    "cotton_farm": (
        (-150, 80, 60, 80), (-90, 80, 60, 80), (170, -40, 60, 80), (-130, -140, 60, 80),
        (130, -140, 60, 80), (90, -220, 60, 80), (80, 80, 120, 80), (40, -140, 120, 80),
        (-20, 120, 80, 120), (-100, -20, 80, 120), (100, -20, 80, 120), (-60, -160, 80, 120),
        (-100, 150, 80, 60), (60, 150, 80, 60), (180, 90, 80, 60), (180, 30, 80, 60),
        (-180, 10, 80, 60), (-180, -50, 80, 60), (-140, -210, 80, 60), (20, -210, 80, 60),
        (-60, -250, 80, 60),
    ),
    "rubber_farm": (
        (60, 170, 60, 80), (200, 130, 60, 80), (-60, 90, 60, 80), (-180, -10, 60, 80),
        (-120, -10, 60, 80), (200, -10, 60, 80), (120, -110, 60, 80), (180, -110, 60, 80),
        (-140, -170, 60, 80), (-80, -190, 60, 80), (-20, -190, 60, 80), (-30, 170, 120, 80),
        (30, 90, 120, 80), (-50, -110, 120, 80), (-130, 90, 80, 120), (130, 10, 80, 120),
        (50, -130, 80, 120), (130, 160, 80, 60), (130, 100, 80, 60), (210, 60, 80, 60),
        (-150, -100, 80, 60), (130, -180, 80, 60), (50, -220, 80, 60),
    ),
}

_FIELD_LOCAL_PTS: dict[str, tuple[np.ndarray, np.ndarray]] = {}
FIELD_MAX_R: dict[str, float] = {}
for _ftag, _frects in FIELD_PLOTS.items():
    _pts = np.array(
        [[(px + u * sx * 0.5, py + v * sy * 0.5) for u in (-1.0, 0.0, 1.0) for v in (-1.0, 0.0, 1.0)]
         for px, py, sx, sy in _frects],
        dtype=np.float64,
    )
    _FIELD_LOCAL_PTS[_ftag] = (_pts[:, :, 0], _pts[:, :, 1])
    FIELD_MAX_R[_ftag] = float(np.hypot(_pts[:, :, 0], _pts[:, :, 1]).max())


def wrap_pi(a: float) -> float:
    """Wrap angle *a* (rad) into ``[-pi, pi)``."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def sample_hf(T: Any, wx: float, wy: float) -> float:
    """Sample the 4 m heightmap ``T.hf`` at world metre coordinates ``(wx, wy)``."""
    col = int(np.clip(round((wx + T.half) / PX_FINE), 0, T.n - 1))
    row = int(np.clip(round((T.half - wy) / PX_FINE), 0, T.n - 1))
    return float(T.hf[row, col])


def field_plot_water_stats(
    T: Any,
    tag: str,
    wx0: float,
    wy0: float,
    a: float,
    h_min_dry: float = 0.8,
) -> tuple[int, int]:
    """Evaluate all exact TF3 field plots of *tag* at ``(wx0, wy0, angle=a)`` on the
    4 m heightmap. Returns ``(n_wet, n_straddle)``:
      - ``n_wet``: plots with any corner/edge/centre below *h_min_dry* (0.8 m)
      - ``n_straddle``: plots that poke across the shoreline into water/surf."""
    if tag not in _FIELD_LOCAL_PTS:
        return 0, 0
    lx, ly = _FIELD_LOCAL_PTS[tag]
    ca, sa = math.cos(a), math.sin(a)
    wx = wx0 + lx * ca - ly * sa
    wy = wy0 + lx * sa + ly * ca
    cols = np.clip(np.round((wx + T.half) / PX_FINE).astype(np.int64), 0, T.n - 1)
    rows = np.clip(np.round((T.half - wy) / PX_FINE).astype(np.int64), 0, T.n - 1)
    hs = T.hf[rows, cols]                    # shape (n_plots, 9), index 4 = centre
    hmin = hs.min(axis=1)
    hmax = hs.max(axis=1)
    hc = hs[:, 4]
    wet = hmin < h_min_dry
    straddle = wet & ((hc >= -0.5) | (hmax >= h_min_dry))
    return int(wet.sum()), int(straddle.sum())


def has_dry_field_orientation(
    T: Any,
    tag: str,
    wx0: float,
    wy0: float,
    n_ang: int = 24,
    h_min_dry: float = 0.8,
) -> bool:
    """True when at least one rotation angle keeps ALL TF3 field plots of *tag*
    100% dry (``>= h_min_dry`` m) on the 4 m heightmap."""
    if tag not in _FIELD_LOCAL_PTS:
        return True
    if float(T.d_water[T.cell(wx0, wy0)]) >= FIELD_MAX_R[tag] + 24.0:
        return True
    lx, ly = _FIELD_LOCAL_PTS[tag]           # (P, 9)
    angs = np.linspace(-math.pi, math.pi, n_ang, endpoint=False)
    ca = np.cos(angs)[:, None, None]
    sa = np.sin(angs)[:, None, None]
    wx = wx0 + lx[None] * ca - ly[None] * sa
    wy = wy0 + lx[None] * sa + ly[None] * ca
    cols = np.clip(np.round((wx + T.half) / PX_FINE).astype(np.int64), 0, T.n - 1)
    rows = np.clip(np.round((T.half - wy) / PX_FINE).astype(np.int64), 0, T.n - 1)
    hs = T.hf[rows, cols]                    # (A, P, 9)
    return bool((hs.min(axis=(1, 2)) >= h_min_dry).any())


def ind_dry_radius(tag: str) -> float:
    """Minimum dry clearance radius (m) from industry centre to water so the
    entire rotated ``mesh_equal + street_cross + terrain skirt`` stays dry."""
    geom = IND_GEOM.get(tag)
    if not geom or geom.get("water"):
        return 60.0
    x0, x1, y0, y1 = geom["eq"]
    _, ey = geom["ent"]
    cx0, cx1 = geom["cross_x"]
    r_box = max(
        math.hypot(px, py)
        for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1), (cx0, ey), (cx1, ey))
    )
    pad = 45.0 if tag in FIELD_TAGS else 30.0
    return max(135.0, r_box + pad)
