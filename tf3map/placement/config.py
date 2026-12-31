"""Tuning constants, thresholds, gaps, terrain provinces, site types, and colours."""
from __future__ import annotations

from typing import Any

import numpy as np

from tf3map.common import PX_FINE

# Default --economy per theme lives on tf3map.themes.Theme.placement_economy.

# Default number of settlements aimed for per theme (--target; --towns stays
# the cap): (aim, lowest accepted, highest accepted). The islands theme
# (user, 2026-10-14: "11-14", the pollution balance wants more than the ~10
# town sites): the best extra logical sites only - coastal fishing, valley-mouth,
# plain and upland villages - never filler.
THEME_TARGET: dict[str, tuple[int, int, int]] = {"islands": (13, 11, 14)}

# Spacing between settlement centres per theme (m): town sites (ideal, when
# short of sites) and extra villages (good, marginal sites). Islands (user,
# 2026-10-14: "even 15 is way too dense", the north tip crowded at ~1.9 km):
# towns 2.5 km (2 km when short of sites), extra villages >= 2.5 km from every
# settlement (3 km when marginal); other themes TOWN spacing / EXTRA.
THEME_SPACING: dict[str, dict[str, tuple[float, float]]] = {
    "islands": dict(town=(2500.0, 2000.0), extra=(2500.0, 3000.0)),
}

TOWN: dict[str, Any] = dict(
    r_fp=500.0,        # town footprint radius (m); 4 m check within it:
    rough=0.30,        # ... at most this share rough (dry, slope >= flat_s)
    flat_s=0.04,
    dry=0.55,          # ... at least this share dry (coastal towns ok)
    slope=0.05,        # ... mean slope of the dry part below this
    loose=(0.40, 0.5, 0.065),  # rough, dry, slope for small hill-valley towns, when short of sites
    spacing=2000.0,    # distance between town centres (m; vanilla export: min 2009 m)
    min_spacing=1800.0,  # ... relaxed to this when short of sites, never less
    h_max=150.0,       # no towns above this (m) ...
    h_up=260.0,        # ... except basin and pass-gateway towns
    shore=120.0,       # town centre at least this far from water (m) ...
    head=700.0,        # ... and from the head of a river (no town astride its creek)
    edge=1000.0,       # ... and from the map edge (m)
    village=dict(
        r_fp=250.0, rough=0.5, dry=0.9, slope=0.09, h_max=700.0, spacing=1500.0, size=0.6,
        relaxed=(0.6, 0.85, 0.11),  # rough, dry, slope when short of village sites
        # small villages on upper-course valley floors and mountain shelves
        # (hills and range): footprint radius, rough/dry/slope limits, ...
    ),
    density=0.2,       # game: maxNumberPerArea (towns per km^2 of map)
    share=0.4,         # game default: floor(share * floor(density * km^2))
)

# The editor's Main Street Connections: Euclidean MST of the towns (Prim),
# each edge routed with A*; bridges at most 250 m (townConnectionMaxBridgeLength),
# no tunnels; one failed edge splits the network. Our margins:
ROUTE: dict[str, float] = dict(
    grade=0.10,       # max road grade on the 16 m grid
    kg=0.3,           # cost weight of grade (share of length at full grade)
    bridge=150.0,     # longest bridge (m)
    bridge_cost=2.0,  # bridge length counts double
    low_bank=2.0,     # bridge banks below this (m) ...
    low_pen=400.0,    # ... cost this much extra (ramps: "Too Much Incline")
    water_run=150.0,  # more water than this on the straight town-town line ...
    detour=1.25,      # ... and the road must stay within this x straight (+ 200 m)
    water_max=350.0,  # never more water than this on the line (game log: 344 m connected) ...
    round_max=650.0,  # ... islands theme: up to this much when a land route round the water (no
    round_ratio=2.0,  # bridge) is <= round_ratio x straight - unverified in the editor (user's
                      # test, 2026-10-14: a village across Tulang Naga's NE inlet)
    ratio=1.6,        # route length <= ratio * straight + slack
    slack=1000.0,
    landing=600.0,    # ship -> land transfer for water industries in chain routes
)

CHAIN_FLAG: float = 1.8                                     # chain links with route / straight above this are flagged
CHAIN_MAX: tuple[float, ...] = (9000.0, 9000.0, 12000.0, np.inf)  # route cost limit to the nearest input per relax level

# Plateau tops and upland plains: flat (slope < 5 %) ground rising rise m
# above the lowest ground within r_low, not a floor among high mountains
# (at most `above` m of higher ground within 500 m), at least `area` km^2,
# steep ground along >= `rim` of its edge (an escarpment), and a climbable
# (slope < climb) way down to the lowland. One industry per top, at most
# max_sites, for the types with plateau=True (hill_pad types first).
PLATEAU: dict[str, Any] = dict(
    max_sites=4, rise=(40.0, 400.0), r_low=2500.0, above=120.0, area=0.15, climb=0.20, top_slope=0.10,
    block_slope=0.25, block_rise=35.0, block_above=160.0, cliff_rim=0.4,
    rim=0.15,
)

IND_GAP: float = 1000.0         # industries keep this from each other (m; was 800: road collisions)
FIELD_GAP: float = 1300.0       # ... field industries (farms, plantations) from all others
TOWN_GAP: float = 800.0         # industries keep this + 300 m per size above 0.7 from towns (+200 m for fields)
FAR_GAP: float = 1300.0         # ... town = "far" industries
CORRIDOR: float = 400.0         # no other industry this close to an industry's road to its town
MST_ROAD_GAP: float = 260.0     # land industries keep this from passing town-to-town MST roads (m)
MST_ROAD_FIELD_GAP: float = 360.0  # ... field industries (pastures/fields extend ~220-240 m)
APPROACH: tuple[float, float] = (1.35, 400.0)  # industry road to the nearest town (by road) <= a x straight + b m
EDGE_GAP: float = 700.0         # land industries keep this from the map edge (m)
HARBOUR_GAP: float = 700.0      # water industries keep this from natural deep harbours (m)
BRIDGE: float = 250.0           # longest bridge a town road can build (m), for the landmass masks
MASS_KM2: float = 5.0           # a landmass other than the largest hosts towns from this much land
ISLET_KM2: float = 0.8          # islands theme: an islet from this size may take a fishing village
ISLET_SITE_KM2: float = 0.25    # islands theme: islets from this size (without a town) get an island site ...
ISLET_MAX: int = 12             # ... at most this many (1 + 1 per 10 km^2 each)
ISLET_TYPES: tuple[str, ...] = ("forest", "quarry", "rubber_farm", "coal_mine", "iron_ore_mine")

# Preview / overlay colours (RGB)
SEA_LINK: tuple[int, int, int] = (90, 200, 255)      # sea links in the PNG (dashed)
RIDGE_LINK: tuple[int, int, int] = (255, 150, 40)    # ridge links (no road between the sides of a dividing ridge)
CROSS_LINK: tuple[int, int, int] = (255, 80, 220)    # cross-region links in the PNG
REGION_LINE: tuple[int, int, int] = (190, 140, 255)  # region borders and names in the PNG
PLATEAU_RING: tuple[int, int, int] = (255, 140, 0)
ISLAND_RING: tuple[int, int, int] = (0, 230, 255)
EDGE_OK: tuple[int, int, int] = (255, 255, 255)
EDGE_WARN: tuple[int, int, int] = (255, 200, 0)
EDGE_BAD: tuple[int, int, int] = (255, 40, 40)

# Interaction regions (islands theme, or several landmasses): each landmass,
# the main island split along a dividing ridge; chains steered across them
REGION_KM2: float = 2.0               # a region worth a visit has this much land
RIDGE_OPEN_LEVELS: tuple[str, ...] = ("sealed", "hard", "moderate", "open")  # settings.json ridge.open_level 0-3
RIDGE_KM2: float = 15.0               # landmasses from this size are tested for a dividing ridge ...
RIDGE_DETOUR: float = 1.6             # ... split when road / straight between nearby lowland points on the two
                                      # sides averages >= this (and <= RIDGE_WITHIN within a side)
RIDGE_WITHIN: float = 1.5
RIDGE_CREST: float = 150.0            # ... and the border between them runs over high ground (75th percentile, m)
RIDGE_SHARE: float = 0.15             # ... and the smaller side holds >= this share of the landmass
CROSS_W: float = 1.8                  # town needs: weight of a cargo produced in another region
HOME_OFF: float = 0.25                # raw placement weight outside the type's home region

COVER_R: float = 2500.0               # land within this of a town or industry counts as served
GAP_GOAL: float = 3000.0              # fill dead zones until no land is farther than this ...
MAX_FILL: int = 8                     # ... with at most this many extra industries
VILLAGES_ISL: int = 3                 # islands: at most this many upland villages (>= 2.5 km from towns)
DEMAND_FILL_ISL: int = 6              # islands theme, demand mode: at most this many such raw inputs (chain inputs only)

DX: float = 16.0                      # analysis grid (m)
C: int = int(DX / PX_FINE)            # fine pixels per analysis cell
R_SEA: float = 80.0                   # water narrower than 2 * R_SEA is river (or a ria finger)
LEVELS: int = 4                       # relax levels 0 (ideal) .. 3 (loosest)

# 4 m site check per rule: footprint radius (m), mean slope of its dry part
# (min, max), min dry share, optional core (radius, max slope)
CHECK: dict[str, tuple[float, float, float, float, tuple[float, float] | None]] = {
    "paddy": (250, 0.0, 0.05, 0.9, None),
    "lowland_field": (250, 0.0, 0.06, 0.9, None),
    "processing": (250, 0.0, 0.06, 0.9, None),
    "coastal_plant": (300, 0.0, 0.06, 0.85, None),
    "pasture": (200, 0.02, 0.16, 0.8, None),
    "hill_forest": (400, 0.06, 0.7, 0.0, (80, 0.25)),
    "plantation": (300, 0.03, 0.3, 0.0, (80, 0.15)),
    "hill_pad": (150, 0.0, 0.10, 0.9, None),
    "plateau": (150, 0.0, 0.10, 0.95, None),
}
HILL_RULES: tuple[str, ...] = ("hill_forest", "plantation", "hill_pad")
FIELD_RULES: tuple[str, ...] = ("paddy", "lowland_field", "pasture", "plantation")

# Terrain provinces
WATER, PLAIN, HILLS, RANGE, KARST, MESA = range(6)
ZONE_NAMES: dict[int, str] = {PLAIN: "plain", HILLS: "hills", RANGE: "range", KARST: "karst", MESA: "mesa"}

# Province weight per rule (industries): resources in the hills and the range,
# fields and plants on the plains and valley floors, nothing on mesa tops but
# plateau resources (reserved separately)
ZONE_W: dict[str, dict[int, float]] = {
    "paddy": {PLAIN: 1.0, KARST: 0.9, HILLS: 0.6},
    "lowland_field": {PLAIN: 1.0, KARST: 0.8, HILLS: 0.5},
    "pasture": {PLAIN: 1.0, HILLS: 0.9, KARST: 0.8},
    "plantation": {HILLS: 1.0, PLAIN: 0.4, KARST: 0.6, RANGE: 0.4},
    "hill_forest": {HILLS: 1.0, RANGE: 1.1, KARST: 0.8, MESA: 0.7},
    "hill_pad": {HILLS: 1.0, RANGE: 1.2, KARST: 1.0, MESA: 0.8},
    "processing": {PLAIN: 1.0, HILLS: 0.7, KARST: 0.6, RANGE: 0.1},
    "coastal_plant": {PLAIN: 1.0, HILLS: 0.5, KARST: 0.4},
}

# Raw industries that suit each province, for filling dead zones
FILL: dict[int, tuple[str, ...]] = {
    RANGE: ("coal_mine", "iron_ore_mine", "forest", "quarry"),
    HILLS: ("forest", "quarry", "coal_mine", "iron_ore_mine", "livestock_farm"),
    MESA: ("quarry", "forest"),
    KARST: ("quarry", "farm", "forest"),
    PLAIN: ("farm", "cotton_farm", "livestock_farm", "clay_pit", "sand_pit"),
}

# Town site types: label, letter, base priority, base size (mean size factor),
# snap radius (m) from the geographic anchor to a footprint that passes
SITES: dict[str, tuple[str, str, float, float, float]] = {
    "estuary": ("estuary head", "E", 9.0, 2.4, 1300.0),
    "delta": ("delta market town", "D", 8.0, 2.1, 900.0),
    "mouth": ("river mouth", "M", 7.0, 1.7, 1300.0),
    "confluence": ("confluence", "C", 5.5, 1.4, 800.0),
    "basin": ("basin centre", "B", 5.5, 1.4, 900.0),
    "karst": ("karst river town", "K", 5.0, 1.1, 500.0),
    "valley": ("valley mouth", "V", 4.5, 1.0, 800.0),
    "gateway": ("pass gateway", "G", 4.5, 0.9, 600.0),
    "islands": ("karst-bay town", "I", 6.0, 1.0, 1500.0),
    "bayhead": ("bay head", "H", 4.5, 1.0, 1000.0),
    "cove": ("sheltered cove", "c", 3.0, 0.8, 800.0),
    "harbour": ("harbour town", "S", 8.5, 1.9, 1500.0),          # islands theme from here ...
    "beach": ("bay-head beach town", "A", 7.0, 1.5, 1200.0),
    "tombolo": ("isthmus town", "T", 6.0, 1.2, 1500.0),
    "volcano": ("volcano-flank village", "F", 3.5, 0.6, 700.0),
    "islet": ("islet fishing village", "f", 3.0, 0.6, 500.0),
    "fishing": ("fishing village", "w", 2.5, 0.6, 500.0),       # ... island too rough for a town
    "vvillage": ("valley-mouth village", "m", 2.3, 0.65, 0.0),  # extra villages (--target)
    "pvillage": ("plain village", "p", 2.2, 0.65, 0.0),
    "plateau": ("plateau-top town", "Q", 5.0, 0.8, 1500.0),     # ... to here
    "coast": ("coastal plain", "P", 2.0, 0.9, 0.0),
    "plain": ("plain market town", "L", 1.8, 0.9, 0.0),
    "upland": ("hill valley town", "U", 1.5, 0.8, 0.0),
    "village": ("upland village", "v", 1.0, 0.6, 0.0),
    "?": ("unknown", "?", 0.0, 1.0, 0.0),
}

EXTRA: dict[str, Any] = dict(
    q_min=0.35,         # extra villages (--target): lowest site quality (0-1) that is still logical
    q_good=0.55,        # ... below this (or a rougher footprint) the site is marginal:
    spacing=1500.0,     # ... >= this from every settlement (Chaoshan: villages 1.5 km apart),
    marginal=2000.0,    # ... marginal ones >= this
    grid=1500.0,        # candidates: at most one per type within this
    spread=(1500.0, 4000.0),   # ranked by the gap they fill: x0.1 at the first distance to the
                               # nearest settlement, rising to x1 at the second ...
    eff_min=0.3,        # ... and taken only from this effective priority (type prio x quality x
                        # gap): no packing - a fishing village >= ~1.8 km from the next
                        # settlement, an upland village >= ~2.7 km
)

TYPE_ORDER: list[str] = [
    "estuary", "delta", "mouth", "islands", "basin", "karst", "gateway", "confluence", "valley",
    "bayhead", "cove",
]
TYPE_ORDER_ISL: list[str] = [
    "harbour", "beach", "plateau", "islands", "basin", "gateway", "valley", "bayhead", "volcano",
    "islet", "cove", "tombolo", "fishing",
]  # (an isthmus at a tip after the main sites)
