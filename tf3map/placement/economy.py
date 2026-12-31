"""TF3 industry catalogue, economies, cargo demand models, and spawn rules."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def ind(
    rule: str,
    count: int = 0,
    needs: Sequence[tuple[str, ...]] = (),
    near: Sequence[str] = (),
    town: str = "any",
    spacing: float = 3000.0,
    label: str = "",
    colour: tuple[int, int, int] = (255, 255, 255),
    **kw: Any,
) -> dict[str, Any]:
    """Construct an industry specification record."""
    return dict(
        rule=rule, count=count, needs=needs, near=near, town=town, spacing=spacing,
        label=label, colour=colour, **kw,
    )


# Industry catalogue: every TF3 industry (all economies; tag = folder name,
# construction "::/industries/<tag>/<tag>.con"). Recipes and required
# industries follow the game's placementparamsutil.lua and .con stock lists.
# NOTE: Preserve exact dict insertion order for deterministic placement/RNG!
INDUSTRIES: dict[str, dict[str, Any]] = {
    # raw, lowland and hills
    "farm": ind("paddy", 3, town="near", label="farm", colour=(250, 220, 60)),
    "cotton_farm": ind("lowland_field", 1, town="far", label="cotton", colour=(245, 245, 235)),
    "livestock_farm": ind("pasture", 1, needs=[("farm",)], label="livestock", colour=(240, 150, 70)),
    "rubber_farm": ind("plantation", 0, town="far", label="rubber", colour=(130, 210, 90)),
    "quarry": ind("hill_pad", 1, town="far", plateau=True, label="quarry", colour=(175, 175, 175)),
    "oil_well": ind("hill_pad", 0, town="far", plateau=True, label="oil well", colour=(70, 70, 70)),
    "coal_mine": ind("hill_pad", 1, town="far", inland=1.0, plateau=True, label="coal mine",
                     colour=(25, 25, 25)),
    "iron_ore_mine": ind("hill_pad", 1, town="far", inland=1.0, plateau=True, label="iron mine",
                         colour=(175, 85, 60)),
    "forest": ind("hill_forest", 2, town="far", spacing=4000.0, plateau=True, label="forest",
                  colour=(20, 100, 35)),
    "clay_pit": ind("lowland_field", 1, town="near", wet=1.0, label="clay pit", colour=(200, 120, 80)),
    "sand_pit": ind("lowland_field", 0, town="far", wet=0.5, label="sand pit", colour=(230, 205, 150)),
    # raw, on water
    "fishing_grounds": ind("fishing", 2, town="near", spacing=3500.0, water=True, clear=350.0,
                           label="fishing", colour=(80, 220, 240)),
    "oil_platform": ind("offshore", 2, town="far", spacing=1600.0, water=True, clear=450.0,
                        label="oil platform", colour=(30, 30, 30)),
    "sand_excavator": ind("shallows", 1, water=True, clear=350.0, label="sand dredger", colour=(230, 205, 150)),
    # processing
    "saw_mill": ind("processing", 1, needs=[("forest",)], town="near", label="saw mill", colour=(160, 95, 40)),
    "paper_mill": ind("processing", 1, needs=[("saw_mill",)], near=("forest",), wet=1.0,
                      label="paper mill", colour=(235, 235, 255)),
    "oil_refinery": ind("coastal_plant", 1, needs=[("oil_platform", "oil_well")], town="far",
                        label="refinery", colour=(220, 40, 40)),
    "chemical_plant": ind("processing", 1, needs=[("oil_refinery",)], town="far", label="chemicals",
                          colour=(190, 60, 200)),
    "printing_press": ind("processing", 1, needs=[("paper_mill",), ("chemical_plant",)], town="big",
                          label="printing", colour=(120, 160, 255)),
    "bricks_works": ind("processing", 1, needs=[("clay_pit",)], town="near", label="bricks",
                        colour=(170, 60, 40)),
    "cement_plant": ind("processing", 1, needs=[("quarry",)], town="far", label="cement", colour=(130, 130, 140)),
    "glass_works": ind("processing", 1, needs=[("sand_pit", "sand_excavator")], label="glass",
                       colour=(150, 220, 255)),
    "brewery": ind("processing", 1, needs=[("farm",), ("glass_works",)], town="big", label="brewery",
                   colour=(240, 180, 40)),
    "furniture_factory": ind("processing", 1, needs=[("saw_mill",), ("glass_works",)], town="near",
                             label="furniture", colour=(120, 70, 30)),
    "tool_factory": ind("processing", 1, needs=[("saw_mill",), ("chemical_plant",)], label="tools",
                        colour=(200, 160, 90)),
    "steel_mill": ind("processing", 1, needs=[("iron_ore_mine",), ("coal_mine",)], town="far",
                      label="steel mill", colour=(110, 110, 130)),
    "food_factory": ind("processing", 1, needs=[("fishing_grounds", "livestock_farm"), ("steel_mill",)],
                        town="near", label="food factory", colour=(255, 120, 160)),
    "machine_factory": ind("processing", 0, needs=[("steel_mill",), ("chemical_plant",)], label="machines",
                           colour=(90, 110, 140)),
    "weaving_mill": ind("processing", 1, needs=[("cotton_farm", "livestock_farm")], label="weaving",
                        colour=(255, 185, 220)),
    "textile_factory": ind("processing", 1, needs=[("weaving_mill",), ("chemical_plant",)], label="textiles",
                           colour=(255, 90, 200)),
    "tire_factory": ind("processing", 0, needs=[("rubber_farm",)], label="tires", colour=(45, 45, 45)),
    "vehicle_factory": ind("processing", 0, needs=[("tire_factory",), ("machine_factory",), ("steel_mill",)],
                           town="far", label="vehicles", colour=(60, 120, 220)),
}
for _t, _s in INDUSTRIES.items():
    _s.setdefault("file", f"::/industries/{_t}/{_t}.con")
    _s.setdefault("water", False)

# Game data per type: placement tier (economy/placementparamsutil.lua `tier`)
# and the English display name (base/strings/en base.mo INDUSTRIES_<TAG>_NAME).
GAME: dict[str, tuple[int, str]] = {
    "farm": (0, "Crop Farm"), "cotton_farm": (1, "Cotton Farm"), "livestock_farm": (0, "Livestock Farm"),
    "rubber_farm": (2, "Rubber Farm"), "quarry": (0, "Quarry"), "oil_well": (0, "Oil Well"),
    "coal_mine": (1, "Coal Mine"), "iron_ore_mine": (1, "Iron Ore Mine"), "forest": (0, "Logging Camp"),
    "clay_pit": (0, "Clay Pit"), "sand_pit": (1, "Sand Pit"), "fishing_grounds": (0, "Fishing Grounds"),
    "oil_platform": (0, "Oil Platform"), "sand_excavator": (1, "Sand Dredger"), "saw_mill": (0, "Saw Mill"),
    "paper_mill": (1, "Paper Mill"), "oil_refinery": (0, "Oil Refinery"), "chemical_plant": (1, "Chemical Plant"),
    "printing_press": (1, "Printing Factory"), "bricks_works": (0, "Brickworks"),
    "cement_plant": (0, "Cement Plant"), "glass_works": (1, "Glassworks"), "brewery": (1, "Brewery"),
    "furniture_factory": (1, "Furniture Factory"), "tool_factory": (1, "Tools Factory"),
    "steel_mill": (1, "Steel Mill"), "food_factory": (1, "Canning Factory"),
    "machine_factory": (1, "Machine Factory"), "weaving_mill": (1, "Weaving Mill"),
    "textile_factory": (1, "Textile Factory"), "tire_factory": (2, "Tire Factory"),
    "vehicle_factory": (2, "Vehicle Factory"),
}
for _t, _s in INDUSTRIES.items():
    _s["tier"], _s["name"] = GAME[_t]

# Industry sets (--industries).
RAW: tuple[str, ...] = tuple(k for k, v in INDUSTRIES.items() if not v["needs"]) + ("livestock_farm",)

# The game's demand model (economy/*.eco.lua cargoRequiredIndustries): per
# cargo a town needs, the industries of its chain with a weight each.
ECON_REQ: dict[str, dict[str, dict[str, float]]] = {
    "all": {
        "vegetables": {"farm": 0.2131},
        "fish": {"fishing_grounds": 0.1488},
        "meat": {"farm": 0.2841, "livestock_farm": 0.103},
        "planks": {"forest": 0.0781, "saw_mill": 0.0343},
        "fuel": {"oil_platform": 0.103, "oil_refinery": 0.0687, "oil_well": 0.0687},
        "bricks": {"bricks_works": 0.0343, "clay_pit": 0.1065},
        "cement": {"cement_plant": 0.0687, "quarry": 0.2131},
        "beverages": {"brewery": 0.0694, "farm": 0.142, "glass_works": 0.0258, "sand_excavator": 0.0391,
                      "sand_pit": 0.0391},
        "books": {"chemical_plant": 0.0517, "forest": 0.3125, "oil_platform": 0.0773, "oil_refinery": 0.0515,
                  "oil_well": 0.0515, "paper_mill": 0.0687, "printing_press": 0.0687, "saw_mill": 0.1374},
        "clothes": {"chemical_plant": 0.0689, "cotton_farm": 0.0947, "farm": 0.1515, "livestock_farm": 0.0549,
                    "oil_platform": 0.103, "oil_refinery": 0.0687, "oil_well": 0.0687, "textile_factory": 0.0689,
                    "weaving_mill": 0.0689},
        "tinned_food": {"coal_mine": 0.0879, "farm": 0.2841, "fishing_grounds": 0.1488, "food_factory": 0.0687,
                        "iron_ore_mine": 0.0799, "livestock_farm": 0.103, "steel_mill": 0.0258},
        "furniture": {"forest": 0.1562, "furniture_factory": 0.0687, "glass_works": 0.0343,
                      "sand_excavator": 0.0521, "sand_pit": 0.0521, "saw_mill": 0.0687},
        "tools": {"chemical_plant": 0.0165, "forest": 0.0625, "oil_platform": 0.0247, "oil_refinery": 0.0165,
                  "oil_well": 0.0165, "saw_mill": 0.0275, "tool_factory": 0.0413},
        "machines": {"chemical_plant": 0.0236, "coal_mine": 0.2344, "iron_ore_mine": 0.2131,
                     "machine_factory": 0.0794, "oil_platform": 0.0353, "oil_refinery": 0.0235, "oil_well": 0.0235,
                     "steel_mill": 0.0689},
    },
    "tropic": {
        "vegetables": {"farm": 0.2131},
        "fish": {"fishing_grounds": 0.1488},
        "meat": {"farm": 0.2841, "livestock_farm": 0.103},
        "planks": {"forest": 0.0781, "saw_mill": 0.0343},
        "fuel": {"oil_platform": 0.206, "oil_refinery": 0.0687},
        "clothes": {"chemical_plant": 0.0689, "cotton_farm": 0.0947, "farm": 0.1515, "livestock_farm": 0.0549,
                    "oil_platform": 0.206, "oil_refinery": 0.0687, "textile_factory": 0.0689, "weaving_mill": 0.0689},
        "tinned_food": {"coal_mine": 0.0879, "farm": 0.2841, "fishing_grounds": 0.1488, "food_factory": 0.0687,
                        "iron_ore_mine": 0.0799, "livestock_farm": 0.103, "steel_mill": 0.0258},
        "furniture": {"forest": 0.1562, "furniture_factory": 0.0687, "glass_works": 0.0343,
                      "sand_excavator": 0.1042, "saw_mill": 0.0687},
        "tools": {"chemical_plant": 0.0165, "forest": 0.0625, "oil_platform": 0.0495, "oil_refinery": 0.0165,
                  "saw_mill": 0.0275, "tool_factory": 0.0413},
        "machines": {"chemical_plant": 0.0236, "coal_mine": 0.2344, "iron_ore_mine": 0.2131,
                     "machine_factory": 0.0794, "oil_platform": 0.0706, "oil_refinery": 0.0235, "steel_mill": 0.0689},
    },
}
DEMAND_K: float = 2.7

# Raw supply of each tier-0 town cargo: groups of raw types, one of each group
# (alternatives inside a group), for choosing needs the terrain can supply.
DEMAND_RAW: dict[str, tuple[tuple[str, ...], ...]] = {
    "vegetables": (("farm",),),
    "meat": (("livestock_farm",), ("farm",)),
    "fish": (("fishing_grounds",),),
    "planks": (("forest",),),
    "fuel": (("oil_platform", "oil_well"),),
    "bricks": (("clay_pit",),),
    "cement": (("quarry",),),
}
STARTER: tuple[str, ...] = RAW + ("saw_mill", "oil_refinery", "bricks_works", "cement_plant")
SET_COUNTS: dict[str, dict[str, int]] = {"raw": {"rubber_farm": 1}, "starter": {"rubber_farm": 1}, "all": {}}

# Town cargo demands (game: placementparamsutil.getCargoCategories, land use
# and tier): cargo -> (land use, tier, producing industry).
TOWN_CARGOS: dict[str, tuple[str, int, str]] = {
    "vegetables": ("com", 0, "farm"),
    "fish": ("com", 0, "fishing_grounds"),
    "meat": ("com", 0, "livestock_farm"),
    "beverages": ("com", 1, "brewery"),
    "books": ("com", 1, "printing_press"),
    "clothes": ("com", 1, "textile_factory"),
    "tinned_food": ("com", 1, "food_factory"),
    "planks": ("ind", 0, "saw_mill"),
    "fuel": ("ind", 0, "oil_refinery"),
    "bricks": ("ind", 0, "bricks_works"),
    "cement": ("ind", 0, "cement_plant"),
    "furniture": ("ind", 1, "furniture_factory"),
    "machines": ("ind", 1, "machine_factory"),
    "tools": ("ind", 1, "tool_factory"),
    "vehicles": ("ind", 2, "vehicle_factory"),
}

# Cargo types the editor's economy does not know.
ECONOMY_HIDDEN: dict[str, set[str]] = {
    "tropic": {"beverages", "books", "bricks", "cement", "clay", "paper"},
    "all": set(),
}

# Industries the economy lacks (never placed).
ECONOMY_LACKS: dict[str, set[str]] = {
    "tropic": {"brewery", "bricks_works", "cement_plant", "clay_pit", "paper_mill", "printing_press"},
    "all": set(),
}

# The game's stand-ins (industryPlacementFallbacks: primary -> stand-in), placed
# only where the primary finds no site.
ECONOMY_FALLBACK: dict[str, dict[str, str]] = {
    "tropic": {"oil_platform": "oil_well", "sand_excavator": "sand_pit"},
    "all": {},
}

# Raw types whose cargo nothing in the economy consumes: not placed either.
ECONOMY_IDLE: dict[str, set[str]] = {"tropic": {"quarry"}, "all": set()}


def can_spawn(tag: str, have: set[str]) -> bool:
    """Return True if the game can spawn *tag* given the industry tags *have* on the map."""
    return all(have & set(g) for g in INDUSTRIES[tag]["needs"])


def count_by_tag(industries: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Count industries by their tag, preserving encounter order."""
    c: dict[str, int] = {}
    for it in industries:
        tag = it["tag"]
        c[tag] = c.get(tag, 0) + 1
    return c
