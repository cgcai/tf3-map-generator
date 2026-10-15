#!/usr/bin/env python3
"""
place_towns_industries.py - towns and industries sited by geography for a
generated TF3 map, written as a Map Editor "towns_industries" import file
(the same Lua format as the editor's own export).

Usage
  python tools/place_towns_industries.py --map out/vl3/s17 [--towns N] [--target N]
         [--industries demand|raw|starter|all | --all-industries] [--seed 1]
         [--out PREFIX] [--count farm=4 steel_mill=1 ...] [--economy tropic|all]
         [--needs balanced|legacy] [--debug]
         (theme defaults: islands --economy tropic --needs balanced --target 13;
         ria coast --economy all --needs legacy, no target)
  python tools/place_towns_industries.py --map MAP --check FILE.lua
         (evaluate an existing towns_industries file: street MST, coverage, chains)

Inputs   MAP_heightmap.png (16-bit, any 4k+1 size) and MAP_settings.json
         (import Min/Max; optional theme, deep_harbours_xy_m - kept free of
         industries), optional MAP_islands.png / MAP_volcano.png (biome layers)
Outputs  PREFIX_towns_industries.lua  (default PREFIX = MAP)
         PREFIX_placement.png         map with towns (site-type letter), street
                                      MST, industries, chain links, dead zones

Coordinates: x = col*4 - half, y = half - row*4, half = (N-1)*4/2, metres
from the map centre, +y = north (top of the image). Water is h < 0 m.

Model (16 m analysis grid)
  Terrain   slope, sea vs river water, distances, footprint statistics; plateau
            tops (flat tops with an escarpment, and tilted Danxia / cuesta
            blocks with a cliff along their edge); drainage (priority flood +
            D8: catchment area and relief, river mouths, major basins);
            provinces: plain, hills, range (the high ground, one area), karst
            (small steep towers on a flat floor), mesa (plateau tops); hill
            regions; karst-island archipelagos (MAP_islands.png); bay depth.
  Routes    Dijkstra / A* on the grid, 16 directions: road grade <= 10 %,
            bridges <= 150 m (low banks < 2 m penalised), no tunnels. Chain
            routes also pay for the range and hills and count the sea leg (ship)
            plus a landing for water industries.
  Towns     Count: the game's default floor(0.4 * floor(0.2 * map km^2))
            (Large 16, Very Large 21). Geographic site types: estuary head
            (the river's lowest bridging point, where it meets its bay), river
            mouth, delta market town, confluence, basin centre, karst river
            town, valley mouth, pass gateway, karst-bay town (facing an island
            archipelago), bay head, sheltered cove, then coastal-plain, plain
            and hill-valley towns; each snapped to a footprint that passes the
            game's town rules, never on plateau tops or in the range. Bigger
            towns at the main estuary and the delta. Sites are added best first
            (one of each type, then by priority, diversity and spread), >= 2 km
            apart (1.8 km when short), and a site is kept only if the editor's
            Main Street Connections (Euclidean MST of the towns, Prim) still
            passes on every edge: a road route <= 1.6 x straight + 1 km, and
            with > 150 m (max 350 m) of water on the straight line a road close
            to the line (<= 1.25 x straight + 200 m). Calibrated on the game
            log (Lufeng-Nan'an with 344 m of water but a straight road
            connected, Sanrao-Nan'an across a bay did not). Small "gap fill"
            towns go on land still free; one is dropped again when an industry
            finds no room.
  Industry  Terrain rules per type (paddy, pasture, hill forest, hill pad,
            coastal plant, processing, ...) weighted by province and by ROUTE
            cost to their inputs (a site across the range or a bay from its
            inputs is dropped while a same-side site exists; links > 1.8 x
            straight are flagged), to the other inputs of what they feed, and
            to the towns. Every land industry needs a road to a town
            (<= 1.35 x straight + 400 m), a corridor to it clear of other
            industries, 1 km to other industries (1.3 km between fields) and
            800 m + 300 m per town size above 0.7 to towns (+200 m for fields).
  Coverage  Reasons to go everywhere: fishing grounds at each karst
            archipelago (and a quarry on an island when one has a flat pad),
            resource industries in every hill / range / mesa region (1 + 1 per
            15 km^2, until 80 % of it is within 2.5 km), then in the remaining
            dead zones (land > 3 km from any town or industry); an island
            site on each islet / landmass without a town (islands theme, or
            a landmass left without one), see below.
  Sets      --industries demand (default), as the game does: the editor
            generates industries from the towns' cargo needs (map_editor.tl),
            per cargo the chain in economy/<eco>.eco.lua cargoRequiredIndustries,
            count ~ DEMAND_K x towns needing it x weight (fitted on the vanilla
            export, which holds exactly its needs' chains). Needs are picked
            first (balanced, tier 0, suppliable near the town), then only those
            chains are placed; hill resources lean into unserved land, and a
            raw input > 9 km from its processor is moved nearer.
            --industries raw: the primary resources only (farms,
            plantations, forests, mines, quarries, clay/sand pits, oil wells
            and platforms, fishing grounds, sand dredger); the game spawns the
            processors during play (industryDevelopment.spawnIndustries, toward
            the target density over 50 years) wherever one of each of their
            requiredIndustryTags exists, so every raw type is placed and raw
            inputs of one processor are still drawn together. starter: raw +
            the tier-0 processors (saw mill, refinery, brickworks, cement
            plant). all (--all-industries): every chain, as before.
  Needs     The game's start rules (town_needs): every town, village or
            city, starts with one commercial + one industrial need of tier 0
            (vegetables, fish, meat; planks, fuel, bricks, cement); more needs
            come only with town levels 5 / 7 / 9 / 11 during play. In raw mode
            the industrial need waits for the game to spawn its plant (its raw
            input is on the map). With --industries all, cities (size >= 1.8)
            may start with a tier-1 need whose producer is placed.
  Names     The game names industries "<town from its name list> <type>" and
            the import has no name field (we write none: names never stick);
            the log and the PNG give suggested names after the nearest town
            ("Shantou Coal Mine") for renaming. Town names by theme: South
            China (ria_coast), South-East Asian islands (islands).

Themes and landmasses ("theme" in MAP_settings.json; absent = ria_coast)
  Landmass  land joined by water a town road can bridge (BRIDGE = 250 m, the
            editor's limit). Town landmasses: the largest, and every other
            with >= MASS_KM2 of land and a town footprint (islands theme: also
            islets >= ISLET_KM2 with a fishing-village footprint); each gets a
            town, one left without one becomes an island again. Towns and
            road-served industries go on them; the rest of the land is
            "island" land (ship-served sites, cyan ring).
  Sea links The editor's street MST spans ALL towns (Euclidean, Prim) and
            skips an edge it cannot build: an edge between two landmasses
            never connects (A* bridges <= 250 m) - a sea link, served by
            ships, not an error. Every other edge must pass, and each
            landmass's towns must be connected through its own edges: the MST
            may hold only (landmasses with towns - 1) sea links, otherwise a
            town far along a curved island is linked to it across the sea
            and the island's network splits; such a site is skipped. Sea
            links are logged apart and drawn dashed.
  Ships     With several landmasses (or theme islands) chain routes also go
            by ship to a landmass without an input: road to the shore,
            landing, the sea, landing (ROUTE landing each); a landmass with
            an input of the group keeps its road route (same-island first).
  islands   (South-East Asian archipelago, no rivers): all water is sea, the
            river site types (estuary head, river mouth, delta, confluence,
            karst river town) are not used; instead harbour towns (by a
            natural deep harbour from deep_harbours_xy_m: a town, not a
            port), bay-head beach towns (a valley reaching a bay), isthmus
            towns (a tombolo or neck joining two parts of an island),
            volcano-flank villages (lower slopes of MAP_volcano.png, the
            biome layer), islet fishing villages, besides bay heads, coves,
            karst-bay towns, valley mouths, basins, passes and the generic
            coastal / plain / hill towns. Islets and islands without a town
            (a volcano too steep for one) get island industries, 1 + 1 per
            10 km^2 (forest, quarry, plantation, ...; else fishing grounds
            off them), up to ISLET_MAX. All water is one sea (a crater lake
            apart).
  Interaction (islands theme, or several landmasses): make the player
            work all the islands and both sides of the main island's ridge.
            Regions: every landmass >= REGION_KM2 (smaller land: 'islets'),
            a big one (islands theme) split along a dividing ridge
            (ridge_sides): its crest line (the long, narrow band of high
            ground, passes bridged) extended past both ends, kept when roads
            between lowland facing its middle need >= RIDGE_DETOUR x straight
            (over a pass or round an end); else by road lengths alone.
            Road units = landmass x ridge side x road pocket (land roads at
            grade <= 10 % join: steep spurs to the sea cut coasts into
            pockets). A street MST edge between two units is a road edge if
            its route passes edge_check, else a ridge / no-road link (like a
            sea link: the player builds the pass road, a tunnel or ships);
            the editor's network (the passing edges) must hold each unit's
            towns in one piece (mst_split). Ridge openness (0 sealed .. 3
            open) by our own roads (ridge_open_level: no road at <= 10 %
            over or round it = 0/1; settings.json's ridge record is only
            logged): at 0-1 exactly one ridge link crosses it by design (the
            MST's shortest crossing, the tunnel candidate), supply across
            goes by ship; at 2-3 ridge links are avoided. Every region gets a town if one
            fits; towns off the main unit need a road to their shore; the
            gap fill adds fishing villages in coves (islands). Specialisation
            (specialise): a home region per land raw resource (forest,
            quarry, clay, oil; farms too on volcanic soil) - hilly regions
            for forest / quarry / oil, flat ones for clay, seldom the core
            (most towns); raws go there first (others at HOME_OFF; island
            sites in a region without towns), town needs prefer cargo made
            in another region (CROSS_W); then link_regions switches a need
            (or adds a raw input) where a region still has no cross-region
            link. Log + PNG: regions, every cross-region link (by ship /
            over the pass / round the ridge), regions left without one.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from scipy import fft as sfft
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tf3map.common import PX_FINE  # noqa: E402
from tf3map.render import colorize  # noqa: E402


def ind(rule, count=0, needs=(), near=(), town="any", spacing=3000.0, label="", colour=(255, 255, 255),
        **kw):
    return dict(rule=rule, count=count, needs=needs, near=near, town=town, spacing=spacing, label=label,
                colour=colour, **kw)


# Industry catalogue: every TF3 industry (all economies; tag = folder name,
# construction "::/industries/<tag>/<tag>.con"). Recipes and required
# industries follow the game's placementparamsutil.lua and .con stock lists.
#   rule     terrain archetype (rule_* below); a new industry picks one
#   count    default number placed (31: complete chains for every tier-0 town
#            cargo plus books, beverages, clothes, furniture, tools, tinned
#            food, and steel from mines in the range)
#   needs    groups of input industries, one of each group must be placed
#            first; the site is drawn towards them by route. near: extra pull
#   town     near (~2 km route), big (near the larger towns), any, far
#   spacing  minimum distance between two of the type (m)
#   water    onWater; clear = open water needed around the site (m)
#   plateau  may take a plateau top (PLATEAU) for one of its sites
#   wet / inland  rule options (draw to water / to the interior)
INDUSTRIES = {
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
# The game names an industry "<town name> <display name>", the town name drawn
# at random from the map's name list (log: "Bengaluru Crop Farm" on a map whose
# towns we had named); the editor's import record for industries has no name
# field (gui/map_editor/map_editor.tl: position, angle, onWater, fileName, tag),
# so names cannot be imported - we suggest "<nearest town> <display name>".
GAME = {"farm": (0, "Crop Farm"), "cotton_farm": (1, "Cotton Farm"), "livestock_farm": (0, "Livestock Farm"),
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
        "vehicle_factory": (2, "Vehicle Factory")}
for _t, _s in INDUSTRIES.items():
    _s["tier"], _s["name"] = GAME[_t]
# Industry sets (--industries). raw: the primary producers - every type the
# game spawns without inputs (no requiredIndustryTags in placementparamsutil:
# farms, plantations, forest, mines, quarry, clay/sand pits, oil well, and on
# water fishing grounds, oil platform, sand dredger) plus the livestock farm
# (tagged TYPE_RAW; fed grain by a farm). Processors spawn during play once
# one of each of their requiredIndustryTags is on the map, so placing every raw
# type lets every chain appear later. starter: raw + the tier-0 processors
# (saw mill, oil refinery, brickworks, cement plant), which supply the tier-0
# industrial needs every town starts with; the vanilla editor export holds
# only tier-0 types. all: everything in INDUSTRIES with today's counts.
RAW = tuple(k for k, v in INDUSTRIES.items() if not v["needs"]) + ("livestock_farm",)
# The game's demand model (economy/*.eco.lua cargoRequiredIndustries): per
# cargo a town needs, the industries of its chain with a weight each; the
# editor generates industries from the towns' cargo needs (map_editor.tl:
# "include towns when generating industries we need them cargo needs") and
# the vanilla editor export holds exactly the chains of its towns' needs, in
# counts ~= DEMAND_K x (towns needing the cargo) x weight (DEMAND_K fitted
# there: 2.6-2.9 per type; a type shared by two chains, the farm, counted
# once, by the larger). Tier-0 and tier-1 town cargos, weights rounded.
ECON_REQ = {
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
DEMAND_K = 2.7
# raw supply of each tier-0 town cargo: groups of raw types, one of each group
# (alternatives inside a group), for choosing needs the terrain can supply
DEMAND_RAW = {"vegetables": (("farm",),), "meat": (("livestock_farm",), ("farm",)), "fish": (("fishing_grounds",),),
              "planks": (("forest",),), "fuel": (("oil_platform", "oil_well"),), "bricks": (("clay_pit",),),
              "cement": (("quarry",),)}
STARTER = RAW + ("saw_mill", "oil_refinery", "bricks_works", "cement_plant")
SET_COUNTS = {"raw": {"rubber_farm": 1}, "starter": {"rubber_farm": 1}, "all": {}}

# Town cargo demands (game: placementparamsutil.getCargoCategories, land use
# and tier): cargo -> (land use, tier, producing industry). See town_needs for
# the game's progression rules.
TOWN_CARGOS = {
    "vegetables": ("com", 0, "farm"), "fish": ("com", 0, "fishing_grounds"), "meat": ("com", 0, "livestock_farm"),
    "beverages": ("com", 1, "brewery"), "books": ("com", 1, "printing_press"),
    "clothes": ("com", 1, "textile_factory"), "tinned_food": ("com", 1, "food_factory"),
    "planks": ("ind", 0, "saw_mill"), "fuel": ("ind", 0, "oil_refinery"), "bricks": ("ind", 0, "bricks_works"),
    "cement": ("ind", 0, "cement_plant"), "furniture": ("ind", 1, "furniture_factory"),
    "machines": ("ind", 1, "machine_factory"), "tools": ("ind", 1, "tool_factory"),
    "vehicles": ("ind", 2, "vehicle_factory"),
}
# Cargo types the editor's economy does not know: the editor runs the climate's
# economy unless "all industries" was picked, and drops unknown town needs on
# import ("Couldn't find cargo type for category 'beverages'" in the game log).
# tropic.eco.lua removes the cargo categories beverages, books, bricks, cement,
# clay and paper (they exist only in temperate/dry/subarctic).
ECONOMY_HIDDEN = {"tropic": {"beverages", "books", "bricks", "cement", "clay", "paper"}, "all": set()}
# Industries the economy lacks (tropic.eco.lua sets their placementParams to
# nil: "bricks is an infinite resource machine" in a tropical game); never placed.
ECONOMY_LACKS = {"tropic": {"brewery", "bricks_works", "cement_plant", "clay_pit", "paper_mill", "printing_press"},
                 "all": set()}
# The game's stand-ins (industryPlacementFallbacks: primary -> stand-in), placed
# only where the primary finds no site (the tropical refinery and glassworks
# require the oil platform and the sand dredger).
ECONOMY_FALLBACK = {"tropic": {"oil_platform": "oil_well", "sand_excavator": "sand_pit"}, "all": {}}
# Raw types whose cargo nothing in the economy consumes (tropic: stone - its
# only consumer, the cement plant, is gone; a quarry would only serve company
# explorations): not placed either.
ECONOMY_IDLE = {"tropic": {"quarry"}, "all": set()}
# Default --economy per theme (the editor map's economy): the islands theme is
# played with the climate's own Tropical economy; the ria coast with All industries.
THEME_ECONOMY = {"islands": "tropic"}
# Default number of settlements aimed for per theme (--target; --towns stays
# the cap): (aim, lowest accepted, highest accepted). The islands theme
# (user, 2026-10-14: "11-14", the pollution balance wants more than the ~10
# town sites): the best extra logical sites only - coastal fishing, valley-mouth,
# plain and upland villages - never filler.
THEME_TARGET = {"islands": (13, 11, 14)}
# Spacing between settlement centres per theme (m): town sites (ideal, when
# short of sites) and extra villages (good, marginal sites). Islands (user,
# 2026-10-14: "even 15 is way too dense", the north tip crowded at ~1.9 km):
# towns 2.5 km (2 km when short of sites), extra villages >= 2.5 km from every
# settlement (3 km when marginal); other themes TOWN spacing / EXTRA.
THEME_SPACING = {"islands": dict(town=(2500.0, 2000.0), extra=(2500.0, 3000.0))}

# South China (eastern Guangdong / southern Fujian) place names; the largest
# towns take the first MAJOR names, the rest are drawn at random.
MAJOR = ["Shantou", "Chaozhou", "Jieyang", "Shanwei", "Puning"]
NAMES = ["Haifeng", "Lufeng", "Huilai", "Raoping", "Chenghai", "Nan'ao", "Zhangpu", "Yunxiao",
         "Dongshan", "Zhao'an", "Longhai", "Jinjiang", "Shishi", "Hui'an", "Xiapu", "Fuding", "Taishan",
         "Kaiping", "Enping", "Yangjiang", "Dianbai", "Wuchuan", "Lianjiang", "Chao'an", "Jiexi",
         "Chaoyang", "Haimen", "Gurao", "Dahao", "Huanggang", "Jiazi", "Shenquan", "Jinghai", "Liusha",
         "Fengshun", "Pinghe", "Hua'an", "Changtai", "Tong'an", "Nan'an", "Anxi", "Xianyou", "Fuqing",
         "Changle", "Sanrao", "Anbu", "Jinzao", "Queshi", "Mianhu", "Shaxi", "Xiashan", "Guanbu"]
# South-East Asian island place names (Thai, Malay / Indonesian, Filipino,
# Taiwanese coast) for the islands theme
MAJOR_ISL = ["Kuah", "Nathon", "Magong", "Hengchun", "Labuan Bajo"]
NAMES_ISL = ["Patong", "Chalong", "Rawai", "Kata", "Karon", "Kamala", "Lamai", "Chaweng", "Maenam", "Bophut",
             "Thong Sala", "Haad Rin", "Ao Nang", "Saladan", "Ban Tai", "Sanur", "Amed", "Candidasa", "Lovina",
             "Senggigi", "Padang Bai", "Kuta", "Batu Ferringhi", "Teluk Bahang", "Tanjung Bungah", "Tekek",
             "Juara", "Salang", "Air Batang", "Pantai Cenang", "Kenting", "Fangliao", "Checheng", "Donggang",
             "Baisha", "Huxi", "Xiyu", "Coron", "El Nido", "Puerto Galera", "Sabang", "Port Barton", "Moalboal",
             "Panglao", "Alona", "Siquijor", "Malapascua", "Bantayan", "Basco", "Romblon", "Culion", "Taytay",
             "Banda Neira", "Ternate", "Tidore", "Likupang", "Bunaken", "Hin Kong"]
NAME_SETS = {"ria_coast": (MAJOR, NAMES, "Xincun"), "islands": (MAJOR_ISL, NAMES_ISL, "Kampung Baru")}

TOWN = dict(r_fp=500.0,        # town footprint radius (m); 4 m check within it:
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
            village=dict(r_fp=250.0, rough=0.5, dry=0.9, slope=0.09, h_max=700.0, spacing=1500.0, size=0.6,
                         relaxed=(0.6, 0.85, 0.11)),  # rough, dry, slope when short of village sites
                               # small villages on upper-course valley floors and mountain shelves
                               # (hills and range): footprint radius, rough/dry/slope limits, ...
            density=0.2,       # game: maxNumberPerArea (towns per km^2 of map)
            share=0.4)         # game default: floor(share * floor(density * km^2))
# The editor's Main Street Connections: Euclidean MST of the towns (Prim),
# each edge routed with A*; bridges at most 250 m (townConnectionMaxBridgeLength),
# no tunnels; one failed edge splits the network. Our margins:
ROUTE = dict(grade=0.10,       # max road grade on the 16 m grid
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
             landing=600.0)    # ship -> land transfer for water industries in chain routes
CHAIN_FLAG = 1.8               # chain links with route / straight above this are flagged
# Plateau tops and upland plains: flat (slope < 5 %) ground rising rise m
# above the lowest ground within r_low, not a floor among high mountains
# (at most `above` m of higher ground within 500 m), at least `area` km^2,
# steep ground along >= `rim` of its edge (an escarpment), and a climbable
# (slope < climb) way down to the lowland. One industry per top, at most
# max_sites, for the types with plateau=True (hill_pad types first).
PLATEAU = dict(max_sites=4, rise=(40.0, 400.0), r_low=2500.0, above=120.0, area=0.15, climb=0.20, top_slope=0.10,
               block_slope=0.25, block_rise=35.0, block_above=160.0, cliff_rim=0.4,
               rim=0.15)
IND_GAP = 1000.0               # industries keep this from each other (m; was 800: road collisions)
FIELD_GAP = 1300.0             # ... field industries (farms, plantations) from all others
TOWN_GAP = 800.0               # industries keep this + 300 m per size above 0.7 from towns
                               # (+200 m for fields): the game log's "Collision" failures were
                               # industries 910-1045 m from towns of size 1.4-2.0 (built up)
FAR_GAP = 1300.0               # ... town = "far" industries
CORRIDOR = 400.0               # no other industry this close to an industry's road to its town
APPROACH = (1.35, 400.0)       # industry road to the nearest town (by road) <= a x straight + b m
EDGE_GAP = 700.0               # land industries keep this from the map edge (m)
HARBOUR_GAP = 700.0            # water industries keep this from natural deep harbours (m)
BRIDGE = 250.0                 # longest bridge a town road can build (m), for the landmass masks
MASS_KM2 = 5.0                 # a landmass other than the largest hosts towns from this much land
ISLET_KM2 = 0.8                # islands theme: an islet from this size may take a fishing village
ISLET_SITE_KM2 = 0.25          # islands theme: islets from this size (without a town) get an island site ...
ISLET_MAX = 12                 # ... at most this many (1 + 1 per 10 km^2 each)
ISLET_TYPES = ("forest", "quarry", "rubber_farm", "coal_mine", "iron_ore_mine")
SEA_LINK = (90, 200, 255)      # sea links in the PNG (dashed)
RIDGE_LINK = (255, 150, 40)    # ridge links (no road between the sides of a dividing ridge)
# Interaction regions (islands theme, or several landmasses): each landmass,
# the main island split along a dividing ridge; chains steered across them
REGION_KM2 = 2.0               # a region worth a visit has this much land
RIDGE_LEVELS = ("sealed", "hard", "moderate", "open")   # settings.json ridge.open_level 0-3
RIDGE_KM2 = 15.0               # landmasses from this size are tested for a dividing ridge ...
RIDGE_DETOUR = 1.6             # ... split when road / straight between nearby lowland points on the two
                               # sides averages >= this (and <= RIDGE_WITHIN within a side)
RIDGE_WITHIN = 1.5
RIDGE_CREST = 150.0            # ... and the border between them runs over high ground (75th percentile, m)
RIDGE_SHARE = 0.15             # ... and the smaller side holds >= this share of the landmass
CROSS_W = 1.8                  # town needs: weight of a cargo produced in another region
HOME_OFF = 0.25                # raw placement weight outside the type's home region
CROSS_LINK = (255, 80, 220)    # cross-region links in the PNG (thick: inputs; thin: supply to a region's towns)
REGION_LINE = (190, 140, 255)  # region borders and names in the PNG
COVER_R = 2500.0               # land within this of a town or industry counts as served
GAP_GOAL = 3000.0              # fill dead zones until no land is farther than this ...
MAX_FILL = 8                   # ... with at most this many extra industries
VILLAGES_ISL = 3               # islands: at most this many upland villages (>= 2.5 km from towns)
DEMAND_FILL_ISL = 6            # islands theme, demand mode: at most this many such raw inputs (chain inputs only)
DX = 16.0                      # analysis grid (m)
C = int(DX / PX_FINE)          # fine pixels per analysis cell
R_SEA = 80.0                   # water narrower than 2 * R_SEA is river (or a ria finger)
LEVELS = 4                     # relax levels 0 (ideal) .. 3 (loosest)
# 4 m site check per rule: footprint radius (m), mean slope of its dry part
# (min, max), min dry share, optional core (radius, max slope)
CHECK = {"paddy": (250, 0.0, 0.05, 0.9, None), "lowland_field": (250, 0.0, 0.06, 0.9, None),
         "processing": (250, 0.0, 0.06, 0.9, None), "coastal_plant": (300, 0.0, 0.06, 0.85, None),
         "pasture": (200, 0.02, 0.16, 0.8, None), "hill_forest": (400, 0.06, 0.7, 0.0, (80, 0.25)),
         "plantation": (300, 0.03, 0.3, 0.0, (80, 0.15)), "hill_pad": (150, 0.0, 0.10, 0.9, None),
         "plateau": (150, 0.0, 0.10, 0.95, None)}
HILL_RULES = ("hill_forest", "plantation", "hill_pad")
FIELD_RULES = ("paddy", "lowland_field", "pasture", "plantation")

# terrain provinces
WATER, PLAIN, HILLS, RANGE, KARST, MESA = range(6)
ZONE_NAMES = {PLAIN: "plain", HILLS: "hills", RANGE: "range", KARST: "karst", MESA: "mesa"}
# province weight per rule (industries): resources in the hills and the range,
# fields and plants on the plains and valley floors, nothing on mesa tops but
# plateau resources (reserved separately)
ZONE_W = {"paddy": {PLAIN: 1.0, KARST: 0.9, HILLS: 0.6},
          "lowland_field": {PLAIN: 1.0, KARST: 0.8, HILLS: 0.5},
          "pasture": {PLAIN: 1.0, HILLS: 0.9, KARST: 0.8},
          "plantation": {HILLS: 1.0, PLAIN: 0.4, KARST: 0.6, RANGE: 0.4},
          "hill_forest": {HILLS: 1.0, RANGE: 1.1, KARST: 0.8, MESA: 0.7},
          "hill_pad": {HILLS: 1.0, RANGE: 1.2, KARST: 1.0, MESA: 0.8},
          "processing": {PLAIN: 1.0, HILLS: 0.7, KARST: 0.6, RANGE: 0.1},
          "coastal_plant": {PLAIN: 1.0, HILLS: 0.5, KARST: 0.4}}
# raw industries that suit each province, for filling dead zones
FILL = {RANGE: ("coal_mine", "iron_ore_mine", "forest", "quarry"),
        HILLS: ("forest", "quarry", "coal_mine", "iron_ore_mine", "livestock_farm"),
        MESA: ("quarry", "forest"),
        KARST: ("quarry", "farm", "forest"),
        PLAIN: ("farm", "cotton_farm", "livestock_farm", "clay_pit", "sand_pit")}

# town site types: label, letter, base priority, base size (mean size factor),
# snap radius (m) from the geographic anchor to a footprint that passes
SITES = {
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

T0 = time.time()


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------
# numba kernels: binary heap, Dijkstra / A* router, priority flood, drainage

OFF_I = np.array([-1, 1, 0, 0, -1, -1, 1, 1, -2, -2, 2, 2, -1, -1, 1, 1], np.int64)
OFF_J = np.array([0, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -2, 2, -2, 2], np.int64)
OFF_D = np.hypot(OFF_I, OFF_J)


@njit(cache=True)
def _hpush(hk, hv, n, k, v):
    if n >= hk.size:
        nk = np.empty(hk.size * 2)
        nv = np.empty(hk.size * 2, np.int64)
        nk[:n] = hk[:n]
        nv[:n] = hv[:n]
        hk, hv = nk, nv
    i = n
    hk[i] = k
    hv[i] = v
    while i > 0:
        p = (i - 1) >> 1
        if hk[p] <= hk[i]:
            break
        hk[p], hk[i] = hk[i], hk[p]
        hv[p], hv[i] = hv[i], hv[p]
        i = p
    return hk, hv, n + 1


@njit(cache=True)
def _hpop(hk, hv, n):
    k, v = hk[0], hv[0]
    n -= 1
    hk[0] = hk[n]
    hv[0] = hv[n]
    i = 0
    while True:
        a = 2 * i + 1
        if a >= n:
            break
        b = a + 1
        c = b if b < n and hk[b] < hk[a] else a
        if hk[i] <= hk[c]:
            break
        hk[c], hk[i] = hk[i], hk[c]
        hv[c], hv[i] = hv[i], hv[c]
        i = c
    return k, v, n


@njit(cache=True)
def _dijkstra(h, ok, wet, mult, init, init_len, dx, gmax, kg, bmax, bmult, low_bank, low_pen, target, hw):
    """Multi-source Dijkstra (A* towards `target` with heuristic weight hw)
    over the cells `ok`, 16 directions, edge grade <= gmax; from a shore
    cell, straight bridges over `wet` cells up to bmax metres. Returns cost,
    length (m) of the cheapest route, predecessor and source cell."""
    ny, nx = h.shape
    N = ny * nx
    cost = np.full(N, np.inf)
    length = np.full(N, np.inf)
    pred = np.full(N, -1, np.int64)
    src = np.full(N, -1, np.int64)
    done = np.zeros(N, np.bool_)
    hk = np.empty(N + 64)
    hv = np.empty(N + 64, np.int64)
    n = 0
    ti, tj = 0, 0
    if target >= 0:
        ti, tj = target // nx, target % nx
    for k in range(N):
        i, j = k // nx, k % nx
        if init[i, j] < np.inf and ok[i, j]:
            cost[k] = init[i, j]
            length[k] = init_len[i, j]
            src[k] = k
            p = cost[k]
            if target >= 0:
                p += hw * dx * math.hypot(i - ti, j - tj)
            hk, hv, n = _hpush(hk, hv, n, p, k)
    while n > 0:
        p, u, n = _hpop(hk, hv, n)
        if done[u]:
            continue
        done[u] = True
        if u == target:
            break
        ui = u // nx
        uj = u - ui * nx
        cu = cost[u]
        hu = h[ui, uj]
        mu = mult[ui, uj]
        shore = False
        for q in range(16):
            di, dj = OFF_I[q], OFF_J[q]
            vi, vj = ui + di, uj + dj
            if vi < 0 or vi >= ny or vj < 0 or vj >= nx:
                continue
            if not ok[vi, vj]:
                if q < 8 and wet[vi, vj]:
                    shore = True
                continue
            if q >= 8:      # knight move: both cells it straddles must be passable
                ai, aj = ui + int(di / 2), uj + int(dj / 2)
                if not ok[ai, aj] or not ok[ui + di - int(di / 2), uj + dj - int(dj / 2)]:
                    continue
            v = vi * nx + vj
            if done[v]:
                continue
            L = OFF_D[q] * dx
            g = abs(h[vi, vj] - hu) / L
            if g > gmax:
                continue
            t = g / gmax
            c = cu + L * 0.5 * (mu + mult[vi, vj]) * (1.0 + kg * t * t)
            if c < cost[v]:
                cost[v] = c
                length[v] = length[u] + L
                pred[v] = u
                src[v] = src[u]
                p = c
                if target >= 0:
                    p += hw * dx * math.hypot(vi - ti, vj - tj)
                hk, hv, n = _hpush(hk, hv, n, p, v)
        if shore and bmax > 0:
            for q in range(16):
                di, dj = OFF_I[q], OFF_J[q]
                Lq = OFF_D[q] * dx
                s = 1
                while s * Lq <= bmax + 0.5 * dx:
                    vi, vj = ui + di * s, uj + dj * s
                    if vi < 0 or vi >= ny or vj < 0 or vj >= nx:
                        break
                    if ok[vi, vj]:
                        if s > 1:
                            v = vi * nx + vj
                            L = s * Lq
                            if not done[v] and abs(h[vi, vj] - hu) / L <= gmax:
                                c = cu + L * bmult
                                if min(hu, h[vi, vj]) < low_bank:
                                    c += low_pen
                                if c < cost[v]:
                                    cost[v] = c
                                    length[v] = length[u] + L
                                    pred[v] = u
                                    src[v] = src[u]
                                    p = c
                                    if target >= 0:
                                        p += hw * dx * math.hypot(vi - ti, vj - tj)
                                    hk, hv, n = _hpush(hk, hv, n, p, v)
                        break
                    if not wet[vi, vj]:
                        break
                    s += 1
    return cost.reshape((ny, nx)), length.reshape((ny, nx)), pred, src


@njit(cache=True)
def _flood(h, outlet):
    """Priority flood from the outlet cells: each cell drains to the
    neighbour it was flooded from (its lowest neighbour, pits filled).
    Returns receivers (-1 at outlets) and the processing order."""
    ny, nx = h.shape
    N = ny * nx
    rec = np.full(N, -1, np.int64)
    order = np.empty(N, np.int64)
    seen = np.zeros(N, np.bool_)
    hk = np.empty(N + 64)
    hv = np.empty(N + 64, np.int64)
    n = 0
    for k in range(N):
        if outlet[k // nx, k % nx]:
            seen[k] = True
            hk, hv, n = _hpush(hk, hv, n, h[k // nx, k % nx], k)
    m = 0
    while n > 0:
        f, u, n = _hpop(hk, hv, n)
        order[m] = u
        m += 1
        ui = u // nx
        uj = u - ui * nx
        for q in range(8):
            vi, vj = ui + OFF_I[q], uj + OFF_J[q]
            if 0 <= vi < ny and 0 <= vj < nx:
                v = vi * nx + vj
                if not seen[v]:
                    seen[v] = True
                    rec[v] = u
                    hk, hv, n = _hpush(hk, hv, n, max(h[vi, vj], f + 1e-5), v)
    return rec, order[:m]


@njit(cache=True)
def _accum(rec, order, w):
    a = w.copy()
    for k in range(order.size - 1, -1, -1):
        u = order[k]
        if rec[u] >= 0:
            a[rec[u]] += a[u]
    return a


@njit(cache=True)
def _drain(rec, order, sea, A):
    """Mouth cell (last cell before the sea) of every cell, and per cell the
    largest and second largest donor areas and the main donor."""
    N = rec.size
    mouth = np.full(N, -1, np.int64)
    for k in range(order.size):
        u = order[k]
        r = rec[u]
        if r < 0:
            continue
        mouth[u] = u if sea[r] else mouth[r]
    top1 = np.zeros(N)
    top2 = np.zeros(N)
    md = np.full(N, -1, np.int64)
    for u in range(N):
        r = rec[u]
        if r < 0:
            continue
        a = A[u]
        if a > top1[r]:
            top2[r] = top1[r]
            top1[r] = a
            md[r] = u
        elif a > top2[r]:
            top2[r] = a
    return mouth, top2, md


# --------------------------------------------------------------------------
# grid helpers

_FFT_CACHE = {}


def disk_kernel(r_m):
    r = max(1, int(round(r_m / DX)))
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.float64)


def conv_same(a, k):
    """Linear 'same' convolution via real FFT (kernel spectra cached)."""
    s = [sfft.next_fast_len(a.shape[d] + k.shape[d] - 1, real=True) for d in (0, 1)]
    key = (k.shape, float(k.sum()), tuple(s))
    if key not in _FFT_CACHE:
        _FFT_CACHE[key] = sfft.rfft2(k, s)
    out = sfft.irfft2(sfft.rfft2(a, s) * _FFT_CACHE[key], s)
    o0, o1 = (k.shape[0] - 1) // 2, (k.shape[1] - 1) // 2
    return out[o0:o0 + a.shape[0], o1:o1 + a.shape[1]]


def blur(a, sigma_m):
    """Gaussian blur with sigma in metres; decimated for large sigmas."""
    f = max(1, int(sigma_m / DX / 6))
    if f == 1:
        return ndimage.gaussian_filter(a.astype(np.float64), sigma_m / DX)
    n0, n1 = a.shape
    m0, m1 = -(-n0 // f), -(-n1 // f)
    p = np.pad(a.astype(np.float64), ((0, m0 * f - n0), (0, m1 * f - n1)), mode="edge")
    c = ndimage.gaussian_filter(p.reshape(m0, f, m1, f).mean((1, 3)), sigma_m / DX / f)
    return ndimage.zoom(c, f, order=1, grid_mode=True, mode="nearest")[:n0, :n1]


def smooth_noise(shape, rng, sigma_m):
    z = blur(rng.standard_normal(shape), sigma_m)
    return z / (z.std() + 1e-9)


def edt(m):
    """Distance (m) from every cell to the nearest True cell of m."""
    return ndimage.distance_transform_edt(~m) * DX if m.any() else np.full(m.shape, 1e9)


def dist_to(points, shape):
    """Distance (m) from every cell to the nearest of points [(i, j), ...]."""
    if not len(points):
        return np.full(shape, 1e9)
    m = np.zeros(shape, bool)
    for i, j in points:
        m[i, j] = True
    return edt(m)


def window(shape, i, j, r):
    i0, i1, j0, j1 = max(0, i - r), min(shape[0], i + r + 1), max(0, j - r), min(shape[1], j + r + 1)
    yy, xx = np.ogrid[i0 - i:i1 - i, j0 - j:j1 - j]
    return np.s_[i0:i1, j0:j1], (yy * yy + xx * xx) * DX * DX


def block(score, i, j, r_m):
    sl, d2 = window(score.shape, i, j, int(math.ceil(r_m / DX)))
    score[sl][d2 <= r_m * r_m] = -np.inf


def nms(cells, values, r_m, limit=99):
    """Cells sorted by value (desc), dropping any within r_m of a kept one."""
    out = []
    for k in np.argsort(-np.asarray(values), kind="stable"):
        c = cells[k]
        if all(math.hypot(c[0] - o[0], c[1] - o[1]) * DX >= r_m for o, _ in out):
            out.append((tuple(int(v) for v in c), float(values[k])))
            if len(out) >= limit:
                break
    return out


def gauss(x, mu, sd):
    return np.exp(-((x - mu) / sd) ** 2)


def cdist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]) * DX


# --------------------------------------------------------------------------
# terrain analysis on the 16 m grid

class Terrain:
    def __init__(self, prefix):
        with open(prefix + "_settings.json") as f:
            settings = json.load(f)
        s = settings["import_settings"]
        self.settings = settings
        self.theme = settings.get("theme", "ria_coast")
        isl_theme = self.theme == "islands"
        v = np.asarray(Image.open(prefix + "_heightmap.png"))
        lo, hi = float(s["Minimum Height"]), float(s["Maximum Height"])
        self.hf = (lo + v.astype(np.float32) * np.float32((hi - lo) / 65535.0))
        n = self.hf.shape[0]
        assert self.hf.shape == (n, n) and (n - 1) % C == 0, "square 4k+1 heightmap expected"
        self.n, self.half = n, (n - 1) * PX_FINE / 2
        self.km2 = ((n - 1) * PX_FINE / 1000) ** 2
        gy, gx = np.gradient(self.hf, PX_FINE)
        s4 = np.hypot(gx, gy)
        del gy, gx
        self.s16 = ndimage.uniform_filter(s4, C + 1)                # 16 m mean slope at 4 m spacing
        del s4
        sub = np.s_[::C, ::C]
        self.h = ndimage.uniform_filter(self.hf, C + 1)[sub]
        self.slope = self.s16[sub]
        hmin = ndimage.minimum_filter(self.hf, C + 1)[sub]
        self.hmax = ndimage.maximum_filter(self.hf, C + 1)[sub]
        nc = self.nc = self.h.shape[0]
        self.land = hmin > 0.5                                       # every 4 m pixel dry
        wet = self.wet = self.h < 0
        # sea = opening of the water by R_SEA, largest body; the rest is river
        core = ndimage.distance_transform_edt(wet) * DX > R_SEA
        lab, nl = ndimage.label(core)
        if nl:
            core = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        self.sea = wet & (ndimage.distance_transform_edt(~core) * DX <= R_SEA + DX)
        self.river = wet & ~self.sea
        if isl_theme:                        # no rivers: narrow straits, lagoons and inlets are sea too
            lab, nl = ndimage.label(wet, structure=np.ones((3, 3)))   # (a crater lake is not)
            self.sea = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1 if nl else wet.copy()
            self.river = np.zeros_like(wet)
        self.d_sea, self.d_river, self.d_water = edt(self.sea), edt(self.river), edt(wet)
        self.d_land = edt(~wet)                                      # for water cells: to the shore
        self.d_mouth = edt(self.river & ndimage.binary_dilation(self.sea, iterations=2))
        # river heads (where the water ends inland; a creek valley goes on
        # above): per river, its water cell farthest from the sea
        lab, nl = ndimage.label(self.river, structure=np.ones((3, 3)))
        heads = []
        if nl:
            sz = np.bincount(lab.ravel(), minlength=nl + 1)
            for k, c in enumerate(ndimage.maximum_position(self.d_sea, lab, np.arange(1, nl + 1)), 1):
                if sz[k] * DX * DX >= 0.05e6:
                    heads.append(c)
        self.heads = heads
        self.d_head = dist_to(heads, wet.shape)
        self.harbours = [self.cell(x, y) for x, y in settings.get("deep_harbours_xy_m", [])]
        self.d_harbour = dist_to(self.harbours, wet.shape)
        i = np.arange(nc)
        e = np.minimum(i, nc - 1 - i) * DX
        self.d_edge = np.minimum(e[:, None], e[None, :])
        w = 2 * int(500 / DX) + 1
        self.relief = ndimage.maximum_filter(self.h, w) - ndimage.minimum_filter(self.h, w)
        # volcano (islands theme): the biome layer MAP_volcano.png, for flank villages
        self.volcano = np.zeros(wet.shape, bool)
        p = prefix + "_volcano.png"
        if isl_theme and os.path.exists(p):
            m = np.asarray(Image.open(p).convert("L")) > 127
            if m.shape == self.hf.shape:
                self.volcano = ndimage.uniform_filter(m.astype(np.float32), C + 1)[::C, ::C] > 0.3
        # flat ground = connected gentle (< 4 %) dry land; big flats >= 0.3 km^2
        self.flat = self.land & (self.slope < 0.04) & (self.h > 0.5)
        lab, nl = ndimage.label(self.flat)
        area = np.bincount(lab.ravel()) * DX * DX / 1e6
        area[0] = 0.0
        self.d_bigflat = edt(area[lab] >= 0.3)
        # relative depth of the open sea (rank 0..1 among cells >= 350 m
        # offshore): absolute depths are small on a shallow silty coast
        m = self.sea & (self.d_land >= 350)
        self.depth_rank = np.zeros(self.h.shape)
        if m.any():
            order = np.argsort(-self.h[m], kind="stable")
            r = np.empty(order.size)
            r[order] = np.arange(order.size) / max(1, order.size - 1)
            self.depth_rank[m] = r
        self.coastal = 0.6 + 0.4 * np.exp(-self.d_sea / 4000)       # coastal lowland preference
        # contour directions for angles (gradient of the smoothed surface)
        gy, gx = np.gradient(blur(self.h, 200), DX)
        self.gx, self.gy = gx, -gy                                   # east, north
        gy, gx = np.gradient(blur(np.minimum(self.d_sea, 3000), 100), DX)
        self.cx, self.cy = gx, -gy
        self._disk, self._den = {}, {}
        self.fields = {"slope": self.slope, "land": self.land.astype(np.float32),
                       "dry_slope": np.where(self.land, self.slope, 0).astype(np.float32),
                       "flat3": (self.land & (self.slope < 0.03)).astype(np.float32),
                       "flat4": (self.land & (self.slope < 0.04)).astype(np.float32),
                       "rough4": (self.land & (self.slope >= 0.04)).astype(np.float32),
                       "steep20": (self.slope > 0.20).astype(np.float32),
                       "steep25": (self.slope > 0.25).astype(np.float32),
                       "hilly": (self.relief >= 80).astype(np.float32)}
        self._plateaus()
        self._hydro()
        self._zones()
        self._landmasses()
        self._bays()
        self._archipelagos(prefix)
        self._islets()
        self._hill_regions()

    def _landmasses(self):
        """Landmasses: land joined by water a town road can bridge (BRIDGE),
        labelled in mass_lab (islets too: ship legs run between labels).
        Town landmasses (main): the largest, and every other with >= MASS_KM2
        of land and a (loose) town footprint; islands theme: or a village
        footprint, and islets >= ISLET_KM2 with one (fishing villages).
        keep_masses() turns one that got no town back into island land."""
        wet = self.wet
        lab, nl = ndimage.label(~wet | (self.d_land <= BRIDGE / 2))
        cnt = np.bincount(lab.ravel(), weights=(~wet).ravel())
        cnt[0] = 0
        self.mass_lab = np.where(wet, 0, lab)
        km2 = cnt * DX * DX / 1e6
        big = int(np.argmax(cnt))
        keep = {big: "main"}
        lim = min(MASS_KM2, ISLET_KM2) if self.theme == "islands" else MASS_KM2
        cand = [int(k) for k in np.argsort(-cnt, kind="stable") if k != big and km2[k] >= lim]
        if cand:
            fp = town_mask(self, 400, 600, 84, True, anywhere=True)       # the loosest town footprint
            vil = village_mask(self, True, anywhere=True) & (self.d_water >= TOWN["shore"])
            for k in cand:
                m = lab == k
                if km2[k] >= MASS_KM2 and ((fp & m).any() or self.theme == "islands" and (vil & m).any()):
                    keep[k] = "island"
                elif self.theme == "islands" and (vil & m).any():
                    keep[k] = "islet"
        self.masses = {k: dict(id=k, km2=float(km2[k]), kind=v) for k, v in keep.items()}
        self.main = ~wet & np.isin(lab, list(keep))

    def keep_masses(self, ids):
        """Town landmasses without a town (ids = those with one) become
        island land: ship-served sites only. Returns the dropped ones."""
        gone = [self.masses.pop(k) for k in [k for k in self.masses if k not in ids]]
        for g in gone:
            m = self.mass_lab == g["id"]
            self.main &= ~m
            self.islands |= m
        if gone:
            self._islets(gone)
            self._hill_regions()
        return gone

    def _islets(self, gone=()):
        """Islets for island sites, >= ISLET_SITE_KM2, largest first: in the
        islands theme all land off the town landmasses, else only landmasses
        that got no town (gone)."""
        self.islets = []
        if self.theme == "islands":
            isl = self.islands
        elif gone:
            isl = np.isin(self.mass_lab, [g["id"] for g in gone])
        else:
            return
        lab, nl = ndimage.label(isl, structure=np.ones((3, 3)))
        area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        area[0] = 0
        for k in np.argsort(-area, kind="stable"):
            if area[k] < ISLET_SITE_KM2:
                break
            m = lab == k
            ii, jj = np.nonzero(m)
            self.islets.append(dict(mask=m, km2=float(area[k]), centre=(int(ii.mean()), int(jj.mean()))))

    def _plateaus(self):
        """Plateau tops: see PLATEAU. Sets rise (m above the lowest ground
        within r_low), plateau mask and plateau_id (component label). Two
        kinds: flat tops (100 m mean slope < top_slope) with an escarpment
        along >= rim of their edge, and tilted cuesta / mesa blocks (Danxia:
        back slope up to block_slope) with a cliff (> 70 %) along >= cliff_rim
        of their edge. Flat tops need a climbable way down to the lowland;
        sites on either kind need a road (grade <= 10 %) to a town later."""
        P, nc = PLATEAU, self.nc
        hs = ndimage.gaussian_filter(self.h, 2)
        f = 4                                                        # on a 64 m grid for speed
        low = ndimage.minimum_filter(hs[::f, ::f], size=2 * int(P["r_low"] / (DX * f)) + 1)
        low = np.repeat(np.repeat(low, f, 0), f, 1)[:nc, :nc]
        self.rise = self.h - np.maximum(low, 0.0)
        higher = ndimage.maximum_filter(hs, 2 * int(500 / DX) + 1) - hs
        ds = self.disk("slope", 100)
        cl, _ = ndimage.label(self.land & (self.slope < P["climb"]))   # a way down
        lowland = self.land & (self.rise < 20) & (self.slope < 0.04)
        reach_l = np.unique(cl[lowland])
        reach = np.isin(cl, reach_l[reach_l > 0])
        steep = self.disk("steep20", 160) > 0.15
        cliff = ndimage.maximum_filter((self.slope > 0.7).astype(np.uint8), 2 * int(120 / DX) + 1) > 0
        self.plateau = np.zeros(self.h.shape, bool)
        self.plateau_id = np.zeros(self.h.shape, int)
        n0 = 0
        for top_s, rise0, above, edge, share, area_min, opening, way in (
                (P["top_slope"], P["rise"][0], P["above"], steep, P["rim"], P["area"], 0, reach),
                (P["block_slope"], P["block_rise"], P["block_above"], cliff, P["cliff_rim"], P["area"], 1, True)):
            top = (self.land & (ds < top_s) & (self.rise >= rise0) & (self.rise <= P["rise"][1])
                   & (higher <= above) & ~self.plateau)
            if opening:
                top = ndimage.binary_opening(top, iterations=opening)
            lab, nl = ndimage.label(top)
            if not nl:
                continue
            area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
            rim = top & ~ndimage.binary_erosion(top)
            n_rim = np.bincount(lab[rim], minlength=nl + 1)
            esc = np.bincount(lab[rim], weights=edge[rim], minlength=nl + 1) / np.maximum(n_rim, 1)
            ok = (area >= area_min) & (esc >= share)
            ok[0] = False
            m = top & ok[lab] & way
            self.plateau |= m
            self.plateau_id = np.where(m, lab + n0, self.plateau_id)
            n0 += nl + 1

    def _hydro(self):
        """Drainage on the 16 m grid, the sea as outlet (rivers included)."""
        rec, order = _flood(self.h.astype(np.float64), self.sea)
        cell_km2 = DX * DX / 1e6
        A = _accum(rec, order, np.full(rec.size, cell_km2))
        rel = _accum(rec, order, self.relief.ravel().astype(np.float64))
        mouth, top2, md = _drain(rec, order, self.sea.ravel(), A)
        sh = self.h.shape
        self.rec, self.A = rec, A.reshape(sh)
        self.up_relief = (rel * cell_km2 / A).reshape(sh)
        self.mouth, self.top2, self.main_donor = mouth, top2.reshape(sh), md
        self.chan = (self.A >= 2.0) & ~self.sea                      # streams with >= 2 km^2
        self.d_chan = edt(self.chan)
        # major drainage basins: catchments of mouths with >= 8 km^2
        ok = mouth >= 0
        mA = np.zeros(rec.size)
        mA[ok] = A[mouth[ok]]
        big = np.unique(mouth[ok & (mA >= 8.0)])
        lab = np.zeros(rec.size, np.int64)
        idx = np.searchsorted(big, mouth[ok])
        idx = np.minimum(idx, max(0, big.size - 1))
        hit = big.size > 0
        if hit:
            lab[ok] = np.where(big[idx] == mouth[ok], idx + 1, 0)
        self.basin = lab.reshape(sh)
        self.basin_mouths = [divmod(int(m), self.nc) for m in big]

    def _zones(self):
        """Provinces: range (the high ground, one area), karst (small steep
        towers standing on a flat floor), mesa (plateau tops), hills, plain."""
        land = ~self.wet
        hs = blur(self.h, 400)
        h_r = max(250.0, 0.4 * float(self.h.max()))
        core = land & (hs >= h_r)
        lab, nl = ndimage.label(core)
        area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        area[0] = 0
        core = area[lab] >= 2.0
        rng = (ndimage.binary_dilation(core, disk_kernel(400).astype(bool)) & land & (self.relief >= 80)
               if core.any() else core)
        # karst towers: small, prominent, steep-walled blobs
        steep = self.slope > 0.45
        lab, nl = ndimage.label(steep, structure=np.ones((3, 3)))
        area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        area[0] = 1e9
        prom = self.h - ndimage.minimum_filter(self.h, 2 * int(300 / DX) + 1)
        tower = steep & (area[lab] <= 0.35) & (prom >= 40)
        self.fields["tower"] = tower.astype(np.float32)
        self.fields["floor"] = (land & (self.slope < 0.04) & (self.rise < 30)).astype(np.float32)
        karst = land & (self.disk("tower", 700) >= 0.03) & (self.disk("floor", 700) >= 0.25) & ~rng
        karst = ndimage.binary_closing(karst, iterations=4) & land
        lab, nl = ndimage.label(karst)
        area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        area[0] = 0
        karst &= area[lab] >= 1.0
        mesa = ndimage.binary_dilation(self.plateau, iterations=int(250 / DX)) & land & (self.rise >= 25)
        hills = land & ((self.relief >= 60) | (self.dry_slope(300) >= 0.10))
        z = np.full(self.h.shape, WATER, np.int8)
        z[land] = PLAIN
        z[hills] = HILLS
        z[karst] = KARST
        z[rng] = RANGE
        z[mesa] = MESA
        self.zone = z
        self.karst_density = self.disk("tower", 1200)

    def _bays(self):
        """Bay depth: sea route (m) from the open sea (>= 1.2 km offshore or
        at the map edge) to every sea cell."""
        open_ = self.sea & ((self.d_land >= 1200) | (self.d_edge <= DX))
        init = np.where(open_, 0.0, np.inf)
        z = np.zeros(self.h.shape)
        cost, *_ = _dijkstra(z, self.sea, np.zeros(self.h.shape, np.bool_), np.ones(self.h.shape), init, z,
                             DX, 1e9, 0.0, 0.0, 1.0, 0.0, 0.0, -1, 0.0)
        self.bay = np.where(np.isfinite(cost), cost, 0.0)

    def _archipelagos(self, prefix):
        """Clusters of small islands (Ha Long-style karst islands): islands
        from MAP_islands.png (land off the main landmass) or the heightmap;
        >= 4 islands of <= 0.6 km^2 within 600 m of each other. Islands
        theme: island land = land off the town landmasses (its islands layer
        may cover every island)."""
        p = prefix + "_islands.png"
        if self.theme == "islands":
            isl = ~self.wet & ~self.main
        elif os.path.exists(p):
            m = np.asarray(Image.open(p)) > 127
            isl = ndimage.uniform_filter(m.astype(np.float32), C + 1)[::C, ::C] > 0.3
        else:
            lab, nl = ndimage.label(~self.wet)
            big = np.argmax(np.bincount(lab.ravel())[1:]) + 1 if nl else 0
            isl = ~self.wet & (lab != big)
        isl &= ~self.wet                     # (bridgeable islands count too)
        self.islands = isl
        self.archipelagos = []
        lab, nl = ndimage.label(isl, structure=np.ones((3, 3)))
        if not nl:
            return
        area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        small = isl & (area[lab] <= 0.6)
        cl, ncl = ndimage.label(ndimage.binary_dilation(small, disk_kernel(300).astype(bool)))
        for k in range(1, ncl + 1):
            reg = cl == k
            ids = np.unique(lab[reg & isl])
            ids = ids[ids > 0]
            n_small = int((area[ids] <= 0.6).sum())
            if n_small < 4:
                continue
            cells = isl & np.isin(lab, ids)
            ii, jj = np.nonzero(cells)
            self.archipelagos.append(dict(mask=cells, n=n_small, area=float(area[ids].sum()),
                                          centre=(int(ii.mean()), int(jj.mean())), lab=lab, ids=ids))
        self.archipelagos.sort(key=lambda a: -a["n"])

    def _hill_regions(self):
        """Hill, range and mesa country split into regions: hilly ground
        without its flat valley floors, connected components, the big ones
        split by major drainage basin; regions >= 3 km^2."""
        z = self.zone
        hilly = ((z == HILLS) | (z == RANGE) | (z == MESA)) & self.main
        hilly &= self.disk("flat4", 250) < 0.5
        hilly = ndimage.binary_opening(hilly, iterations=2)
        lab, nl = ndimage.label(hilly)
        key = lab.astype(np.int64) * 1000 + np.where(lab > 0, self.basin, 0)
        area_c = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        key = np.where(area_c[lab] > 30, key, lab.astype(np.int64) * 1000)
        u, inv = np.unique(key.ravel(), return_inverse=True)
        inv = inv.reshape(key.shape)
        area = np.bincount(inv.ravel()) * DX * DX / 1e6
        self.regions = []
        for k, val in enumerate(u):
            if val == 0 or area[k] < 3.0:
                continue
            m = inv == k
            zz = z[m]
            maj = int(np.bincount(zz[zz != WATER], minlength=6).argmax())
            ii, jj = np.nonzero(m)
            self.regions.append(dict(mask=m, area=float(area[k]), zone=maj, centre=(int(ii.mean()), int(jj.mean()))))
        self.regions.sort(key=lambda r: -r["area"])

    def disk(self, name, r_m):
        """Mean of a field over a disk of radius r_m (m), memoised."""
        key = (name, r_m)
        if key not in self._disk:
            k = disk_kernel(r_m)
            if r_m not in self._den:
                self._den[r_m] = conv_same(np.ones(self.h.shape), k)
            self._disk[key] = conv_same(self.fields[name].astype(np.float64), k) / self._den[r_m]
        return self._disk[key]

    def dry_slope(self, r_m):
        """Mean slope of the dry part of a disk (as the 4 m check measures it)."""
        return self.disk("dry_slope", r_m) / np.maximum(self.disk("land", r_m), 1e-3)

    def xy(self, i, j):
        """Analysis cell -> TF3 position (m), on the 4 m grid."""
        return int(round(j * DX - self.half)), int(round(self.half - i * DX))

    def ij(self, x, y):
        """TF3 position -> fine pixel (row, col)."""
        return int(round((self.half - y) / PX_FINE)), int(round((x + self.half) / PX_FINE))

    def cell(self, x, y):
        i, j = self.ij(x, y)
        return min(self.nc - 1, max(0, round(i / C))), min(self.nc - 1, max(0, round(j / C)))

    def stats(self, x, y, r_m):
        """4 m footprint statistics of a disk of radius r_m around (x, y)."""
        i, j = self.ij(x, y)
        sl, d2 = window(self.hf.shape, i, j, int(r_m / PX_FINE))
        disk = d2 * (PX_FINE / DX) ** 2 <= r_m * r_m
        ss, hw = self.s16[sl][disk], self.hf[sl][disk]
        dry = hw > 0.5
        c = self.cell(x, y)
        return dict(h=float(self.hf[i, j]), slope=float(ss[dry].mean()) if dry.any() else 0.0,
                    rough=float((dry & (ss >= TOWN["flat_s"])).mean()), wet=float((hw < 0).mean()),
                    dry=float(dry.mean()), d_sea=float(self.d_sea[c]), rise=float(self.rise[c]),
                    main=bool(self.main[c]))

    def water_run(self, a, b):
        """Longest water run (m) on the straight line between cells a and b
        (4 m samples) and whether a run >= 60 m has a bank below low_bank."""
        (xa, ya), (xb, yb) = self.xy(*a), self.xy(*b)
        n = max(2, int(math.hypot(xb - xa, yb - ya) / PX_FINE) + 1)
        t = np.linspace(0, 1, n)
        ii = np.clip(np.round((self.half - (ya + t * (yb - ya))) / PX_FINE).astype(int), 0, self.n - 1)
        jj = np.clip(np.round((xa + t * (xb - xa) + self.half) / PX_FINE).astype(int), 0, self.n - 1)
        hw = self.hf[ii, jj]
        w = np.concatenate([[False], hw < 0, [False]])
        starts = np.flatnonzero(w[1:] & ~w[:-1])
        ends = np.flatnonzero(~w[1:] & w[:-1])
        step = math.hypot(xb - xa, yb - ya) / (n - 1)
        longest, low = 0.0, False
        for s, e in zip(starts, ends):
            run = (e - s) * step
            longest = max(longest, run)
            if run >= 60:
                ba = hw[max(0, s - 10):s].max() if s > 0 else 99.0
                bb = hw[e:e + 10].max() if e < n else 99.0
                low |= min(ba, bb) < ROUTE["low_bank"]
        return longest, low


def site_check(T, x, y, kind, site=""):
    """The 4 m check shared by selection and validation. kind = "town" or an
    industry tag; site = "plateau" for a plateau site. Returns (stats, problems)."""
    if kind == "town":
        V = TOWN["village"]
        st = T.stats(x, y, V["r_fp"] if site in ("village", "village_r") else TOWN["r_fp"])
        bad = []
        rough, dry, slope = ((V["rough"], V["dry"], V["slope"]) if site == "village" else V["relaxed"]
                             if site == "village_r" else TOWN["loose"]
                             if site == "loose" else (TOWN["rough"], TOWN["dry"], TOWN["slope"]))
        if st["h"] <= 0.5:
            bad.append(f"not on dry land (h {st['h']:.2f})")
        if st["rough"] > rough or st["dry"] < dry or st["slope"] >= slope:
            bad.append(f"footprint rough {st['rough']:.2f}, dry {st['dry']:.2f}, slope {st['slope']:.3f}")
        if not st["main"]:
            bad.append("not on a town landmass")
        if T.d_head[T.cell(x, y)] < TOWN["head"] - DX:
            bad.append(f"only {T.d_head[T.cell(x, y)]:.0f} m from the head of a river")
        return st, bad
    spec = INDUSTRIES[kind]
    if spec["water"]:
        st = T.stats(x, y, spec["clear"])
        ok = st["h"] < 0 and st["wet"] == 1.0
        return st, [] if ok else [f"h {st['h']:.1f}, only {st['wet'] * 100:.0f}% water within {spec['clear']:.0f} m"]
    r, lo, hi, dry_min, core = CHECK["plateau" if site == "plateau" else spec["rule"]]
    st = T.stats(x, y, r)
    bad = []
    if st["h"] <= 0.5:
        bad.append(f"not on dry land (h {st['h']:.2f})")
    if not lo <= st["slope"] <= hi:
        bad.append(f"footprint slope {st['slope']:.3f} outside {lo:.2f}-{hi:.2f}")
    if st["dry"] < dry_min:
        bad.append(f"footprint only {st['dry'] * 100:.0f}% dry")
    if core and T.stats(x, y, core[0])["slope"] > core[1]:
        bad.append(f"core steeper than {core[1]:.2f}")
    if site == "plateau" and st["rise"] < PLATEAU["rise"][0] - 10:
        bad.append(f"only {st['rise']:.0f} m above the lowland")
    if not st["main"] and site != "island":          # island sites ship by water
        bad.append("not on a town landmass")
    return st, bad


# --------------------------------------------------------------------------
# routes

class Router:
    """Road routes (grade <= 10 %, short bridges, no tunnels) and chain
    routes (roads that pay for the range and hills, plus the sea by ship)."""

    def __init__(self, T):
        self.T = T
        self.h = T.h.astype(np.float64)
        self.ok = T.h > 0.25
        self.one = np.ones(T.h.shape)
        z = T.zone
        self.chain_mult = np.select([z == RANGE, z == HILLS, z == KARST, z == MESA], [1.6, 1.15, 1.1, 1.3], 1.0)
        self.no = np.zeros(T.h.shape, np.bool_)
        self.zero = np.zeros(T.h.shape)
        self.shore = self.ok & ndimage.binary_dilation(T.wet, structure=np.ones((3, 3)))
        self.ship = T.theme == "islands" or len(T.masses) > 1     # chain legs by ship between landmasses
        self._cache = {}
        self.calls = 0

    def run(self, init, init_len=None, mode="road", target=-1):
        self.calls += 1
        if init_len is None:
            init_len = np.zeros(init.shape)
        if mode == "sea":
            return _dijkstra(self.zero, self.T.wet, self.no, self.one, init, init_len, DX, 1e9, 0.0, 0.0, 1.0,
                             0.0, 0.0, target, 1.0)
        mult, kg = (self.one, ROUTE["kg"]) if mode == "road" else (self.chain_mult, 1.0)
        return _dijkstra(self.h, self.ok, self.T.wet, mult, init, init_len, DX, ROUTE["grade"], kg,
                         ROUTE["bridge"], ROUTE["bridge_cost"], ROUTE["low_bank"], ROUTE["low_pen"], target,
                         1.0 if mode == "road" else 0.0)

    def run_ok(self, init, ok, grade):
        """Road lengths (m) from init over the cells ok at grade <= grade."""
        self.calls += 1
        return _dijkstra(self.h, ok, self.T.wet, self.one, init, np.zeros(init.shape), DX, grade, ROUTE["kg"],
                         ROUTE["bridge"], ROUTE["bridge_cost"], ROUTE["low_bank"], ROUTE["low_pen"], -1, 1.0)[1]

    def init_at(self, cells, r_m=0.0):
        """Init cost 0 at the cells (or the passable cells within r_m)."""
        init = np.full(self.T.h.shape, np.inf)
        for i, j in cells:
            if r_m:
                sl, d2 = window(init.shape, i, j, int(r_m / DX) + 1)
                init[sl][(d2 <= r_m * r_m) & self.ok[sl]] = 0.0
            init[i, j] = 0.0
        return init

    def land_route(self, a, b):
        """Length (m) of the road route between cells a and b with no bridge at all."""
        self.calls += 1
        init = self.init_at([a], 48.0)
        return float(_dijkstra(self.h, self.ok, self.T.wet, self.one, init, np.zeros(init.shape), DX, ROUTE["grade"],
                               ROUTE["kg"], 0.0, ROUTE["bridge_cost"], ROUTE["low_bank"], ROUTE["low_pen"],
                               b[0] * self.T.nc + b[1], 1.0)[1][b])

    def route(self, a, b):
        """Road route between cells a and b: length, bridges, path."""
        init = self.init_at([a], 48.0)
        cost, length, pred, _ = self.run(init, mode="road", target=b[0] * self.T.nc + b[1])
        L = float(length[b])
        path, br, low = [], 0.0, False
        if np.isfinite(L):
            u = b[0] * self.T.nc + b[1]
            while u >= 0:
                path.append(divmod(int(u), self.T.nc))
                u = pred[u]
            for p, q in zip(path, path[1:]):
                d = cdist(p, q)
                if d > 2.3 * DX:
                    br = max(br, d)
                    low |= min(self.h[p], self.h[q]) < ROUTE["low_bank"]
        return dict(length=L, path=path[::-1], bridge=br, low_bridge=low)

    def nb_min(self, val, aux, mask):
        """Per cell of mask: the smallest val among its 8 neighbours, and
        that neighbour's aux values (float lengths, int members)."""
        nc = self.T.nc
        new = lambda a: np.zeros(val.shape) if a.dtype.kind == "f" else np.full(val.shape, -1, np.int64)
        best = np.full(val.shape, np.inf)
        out = [new(a) for a in aux]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                sl_d = np.s_[max(0, di):nc + min(0, di), max(0, dj):nc + min(0, dj)]
                sl_s = np.s_[max(0, -di):nc + min(0, -di), max(0, -dj):nc + min(0, -dj)]
                sc = np.full(val.shape, np.inf)
                sc[sl_s] = val[sl_d]
                m = mask & (sc < best)
                best[m] = sc[m]
                for a, o in zip(aux, out):
                    sh = new(a)
                    sh[sl_s] = a[sl_d]
                    o[m] = sh[m]
        return best, out

    def chain_field(self, land, water=()):
        """Chain route field from industries at land cells and water cells:
        cost, length (m) and the member cell (flat index) each cell reaches
        first. Water members ship to the nearest landing (+ landing cost);
        with self.ship, land members also ship to landmasses without one."""
        key = (tuple(sorted(land)), tuple(sorted(water)))
        if key in self._cache:
            return self._cache[key]
        nc = self.T.nc
        init = self.init_at(land)
        init_len = np.zeros(init.shape)
        member0 = np.full(init.shape, -1, np.int64)
        for i, j in land:
            member0[i, j] = i * nc + j
        if water:
            init_s = np.full(init.shape, np.inf)
            for i, j in water:
                init_s[i, j] = 0.0
            s_cost, s_len, _, s_src = self.run(init_s, mode="sea")
            best, (blen, bsrc) = self.nb_min(s_cost, (s_len, s_src.reshape(nc, nc)), self.shore)
            m = np.isfinite(best) & (best + ROUTE["landing"] < init)
            init[m] = best[m] + ROUTE["landing"]
            init_len[m] = blen[m] + DX
            member0[m] = bsrc[m]
        cost, length, _, src = self.run(init, init_len, mode="chain")
        member = np.where(src >= 0, member0.ravel()[np.maximum(src, 0)], -1).reshape(init.shape)
        if self.ship and land:
            cost, length, member = self.ship_legs(land, cost, length, member)
        out = (cost.astype(np.float32), length.astype(np.float32), member.astype(np.int64))
        self._cache[key] = out
        return out

    def ship_legs(self, land, cost, length, member):
        """Cells on landmasses without a land member: by ship - road to a
        shore the members reach, landing, the sea, landing, road - where
        that beats their route so far (none, or via a water member). A
        landmass with a member keeps its road route (same-island inputs)."""
        T, nc, lnd = self.T, self.T.nc, ROUTE["landing"]
        U = units(T)                         # (a ridge side no road crosses counts as a landmass)
        off = (U > 0) & ~np.isin(U, np.unique([U[c] for c in land]))
        if not off.any():
            return cost, length, member
        load = np.where(self.shore & ~off & np.isfinite(cost), cost, np.inf)
        s0, (l0, m0) = self.nb_min(load, (length, member), T.wet)    # loading: shore -> adjacent water
        if not np.isfinite(s0).any():
            return cost, length, member
        s_cost, s_len, _, s_src = self.run(np.where(np.isfinite(s0), s0 + lnd, np.inf), l0 + DX, mode="sea")
        s_mem = np.where(s_src >= 0, m0.ravel()[np.maximum(s_src, 0)], -1).reshape(nc, nc)
        best, (blen, bmem) = self.nb_min(s_cost, (s_len, s_mem), self.shore & off)
        c2, l2, _, src2 = self.run(np.where(np.isfinite(best), best + lnd, np.inf), blen + DX, mode="chain")
        m2 = np.where(src2 >= 0, bmem.ravel()[np.maximum(src2, 0)], -1).reshape(nc, nc)
        upd = off & (c2 < cost)
        return np.where(upd, c2, cost), np.where(upd, l2, length), np.where(upd, m2, member)


def prim_mst(pts):
    """Euclidean minimum spanning tree (Prim), edges (a, b) in build order."""
    n = len(pts)
    if n < 2:
        return []
    P = np.array(pts, float)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    inside = np.zeros(n, bool)
    inside[0] = True
    best, frm = D[0].copy(), np.zeros(n, int)
    edges = []
    for _ in range(n - 1):
        b = np.where(inside, np.inf, best)
        k = int(np.argmin(b))
        edges.append((int(frm[k]), k))
        inside[k] = True
        upd = D[k] < best
        best[upd], frm[upd] = D[k][upd], k
    return edges


def edge_check(T, R, a, b):
    """Checks for one street connection between town cells a and b:
    a road route (grade <= 10 %, bridges <= 150 m) no longer than ratio x
    straight + slack; and where the straight line crosses more than
    water_run m of water, the route must stay near the line (<= detour x
    straight + 200 m: a short bridge close by). Calibrated on the game log:
    Lufeng-Nan'an (344 m of water on the line, road x0.98) connected,
    Sanrao-Nan'an (296 m, road x2.2 around the bay) did not. Islands theme
    only: water on the line that would fail (> water_run with a detour, or
    > water_max) up to round_max m passes when a land route round it with
    no bridge is <= round_ratio x straight ("round": unverified in the
    editor, logged for the user to check)."""
    D = cdist(a, b)
    water, low = T.water_run(a, b)
    r = R.route(a, b)
    L = r["length"]
    why = []
    wet_fail = water > ROUTE["water_max"] or (water > ROUTE["water_run"] and L > ROUTE["detour"] * D + 200)
    rnd = (T.theme == "islands" and wet_fail and water <= ROUTE["round_max"] and np.isfinite(L)
           and R.land_route(a, b) <= ROUTE["round_ratio"] * D)
    if not np.isfinite(L):
        why.append("no road route (grade <= 10 %, bridges <= 150 m)")
    elif L > ROUTE["ratio"] * D + ROUTE["slack"]:
        why.append(f"route {L / 1000:.1f} km > {ROUTE['ratio']} x straight + {ROUTE['slack'] / 1000:.0f} km")
    elif rnd:
        pass
    elif water > ROUTE["water_max"]:
        why.append(f"{water:.0f} m of water on the straight line")
    elif water > ROUTE["water_run"] and L > ROUTE["detour"] * D + 200:
        why.append(f"{water:.0f} m of water on the straight line and the road detours x{L / D:.2f}")
    ok = not why
    warn = (low and water >= 60) or r["low_bridge"] or water > ROUTE["water_run"]
    out = dict(D=D, water=water, low=low, L=L, ratio=L / max(D, 1.0), ok=ok, warn=warn, why=why,
               path=r["path"], bridge=r["bridge"], low_bridge=r["low_bridge"])
    if rnd and ok:
        out["round"] = True
    return out


def units(T):
    """Road units: landmasses, a dividing ridge's two sides as two
    (make_regions)."""
    return getattr(T, "unit", T.mass_lab)


def link_check(T, R, a, b):
    """edge_check, or a sea link between towns on different landmasses:
    the editor's A* (bridges <= 250 m) finds no road and skips the edge
    ("NOT connected"); ships and ferries serve it. Not an error by itself.
    An edge across a dividing ridge (two road units of one landmass) is a
    road edge when its route over the pass or round the ridge passes
    edge_check, else a ridge link: the editor fails it or builds a long
    road; the player builds the pass road or a tunnel, or ships round."""
    U = units(T)
    if U[a] == U[b]:
        return edge_check(T, R, a, b)
    if T.mass_lab[a] == T.mass_lab[b]:
        r = edge_check(T, R, a, b)
        r["cross"] = True
        if not r["ok"]:
            side = bool(T.region[a] != T.region[b])
            lvl = getattr(T, "ridges", {}).get(int(T.mass_lab[a]), {}).get("level")
            design = side and lvl is not None and lvl <= 1
            what = ("ridge link (by design: open level %d, %s)" % (lvl, RIDGE_LEVELS[lvl]) if design
                    else "ridge link" if side else "no-road link (road pockets)")
            r.update(sea=True, ridge=True, side_link=side, by_design=design,
                     why=[what if design else f"{what}: " + "; ".join(r["why"])])
        return r
    return dict(D=cdist(a, b), water=T.water_run(a, b)[0], low=False, L=np.inf, ratio=np.inf, ok=False, sea=True,
                warn=False, why=["sea link (towns on different landmasses)"], path=[], bridge=0.0, low_bridge=False)


def mst_split(T, cells, res, edges):
    """The street network the editor builds = the passing MST edges. The
    towns of each road unit (a landmass; a dividing ridge's side) must lie
    in one component of it (they may link through the other side of the
    ridge by passing edges); sea links and ridge links (failing edges
    between units) are expected. Returns the number of extra components
    (sum over units of components - 1); 0 on a one-unit map whose edges
    all pass."""
    parent = list(range(len(cells)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for (a, b), r in zip(edges, res):
        if r["ok"]:
            parent[root(a)] = root(b)
    U = units(T)
    comps = {}
    for k, c in enumerate(cells):
        comps.setdefault(int(U[c]), set()).add(root(k))
    return sum(len(v) - 1 for v in comps.values())


def mst_checks(T, R, cells):
    """The editor's street MST over the town cells and each edge's check."""
    edges = prim_mst(cells)
    return edges, [link_check(T, R, cells[a], cells[b]) for a, b in edges]


# --------------------------------------------------------------------------
# interaction regions: landmasses and the sides of a dividing ridge

def compass(di, dj):
    """8-point compass name of a grid offset (rows grow southwards)."""
    a = math.degrees(math.atan2(-di, dj)) % 360
    return ("E", "NE", "N", "NW", "W", "SW", "S", "SE")[int((a + 22.5) // 45) % 8]


def ridge_sides(T, R, mk):
    """Split a landmass along its dividing ridge: by the crest line
    (ridge_spine), else by road lengths alone (ridge_roads: sides no road
    joins). Returns (side masks, crest height m, detour across, within,
    road between the sides, measured open level) or None."""
    return ridge_spine(T, R, mk) or ridge_roads(T, R, mk)


def lowland_points(T, m, n, gap=1000.0):
    """Up to n gentle lowland cells of mask m (< 150 m, slope < 12 %, off
    the shore), >= gap m apart, farthest-point order."""
    cand = np.argwhere(m & T.land & (T.slope < 0.12) & (T.h < 150) & (T.d_water >= 48))
    if not len(cand):
        return []
    pts = [cand[len(cand) // 2]]
    dmin = np.hypot(*(cand - pts[0]).T) * DX
    while len(pts) < n:
        k = int(np.argmax(dmin))
        if dmin[k] < gap:
            break
        pts.append(cand[k])
        dmin = np.minimum(dmin, np.hypot(*(cand - cand[k]).T) * DX)
    return [tuple(int(v) for v in p) for p in pts]


def ridge_open_level(T, R, A, B, crest, beyond=None):
    """Openness of a dividing ridge when settings.json has no
    ridge.open_level (older maps), by road between the sides: 0 sealed (no
    road even at 18 % grade), 1 hard (only a steep pass, <= 18 %), 2
    moderate (a pass at <= 10 % or a way round), 3 open (both: a crossing
    within the crest's span, and a low road, <= 0.3 x the crest, past an
    end)."""
    span = np.ones(A.shape, bool) if beyond is None else ~beyond
    low = T.land & (T.h < min(150.0, 0.4 * crest)) & (T.slope < 0.12)     # lowland on each side, not the crest
    init = np.where(A & span & low & (edt(B) > 500), 0.0, np.inf)   # (not the border cells: a real crossing)
    tgt = B & span & low & (edt(A) > 500)

    def reach(ok, grade):
        return bool(np.isfinite(R.run_ok(init, ok, grade)[tgt]).any())
    if not reach(R.ok, ROUTE["grade"]):
        return 1 if reach(R.ok & span, 0.18) else 0
    over = reach(R.ok & span, ROUTE["grade"])
    round_ = reach(R.ok & (~span | (T.h <= max(60.0, 0.3 * crest))), ROUTE["grade"])
    return 3 if over and round_ else 2


def ridge_spine(T, R, mk):
    """The crest line of a dividing ridge: the high ground (>= 0.45 x the
    landmass top, else 0.38 or 0.32 when low passes split it; 150 m
    smoothed, gaps up to ~600 m bridged),
    its largest band; long (>= 5 km and >= 35 % of the landmass along its
    axis) and narrow (length >= 6 x the spread across it). The spine = median offset from
    the band's axis per 400 m along it (smoothed), extended straight past
    both ends; the land splits by which side of it a cell lies, and past
    the ends (the way round) by which side is nearer by road. Kept when each side holds >= RIDGE_SHARE of the land and
    the ridge is an obstacle: lowland points facing each other across its
    middle 70 % (< 6 km apart) need roads >= RIDGE_DETOUR x straight
    (median) - over a pass or round an end."""
    hs = blur(np.where(mk, T.h, 0.0), 150)
    top = float(hs[mk].max()) if mk.any() else 0.0
    if top < 2 * RIDGE_CREST:
        return None
    mi, mj = np.nonzero(mk)
    for frac in (0.45, 0.38, 0.32):          # lower passes split the band at 0.45: try lower contours
        hi = mk & (hs >= frac * top)
        lab, nl = ndimage.label(ndimage.binary_dilation(hi, disk_kernel(300).astype(bool)))
        if not nl:
            continue
        k = int(np.argmax(np.bincount(lab[hi], minlength=nl + 1)[1:])) + 1
        band = hi & (lab == k)
        ii, jj = np.nonzero(band)
        ci, cj = ii.mean(), jj.mean()
        w, vec = np.linalg.eigh(np.cov(np.vstack([ii - ci, jj - cj])))
        u, v = vec[:, 1], np.array([-vec[1, 1], vec[0, 1]])
        pr = ((ii - ci) * u[0] + (jj - cj) * u[1]) * DX
        pe = ((ii - ci) * v[0] + (jj - cj) * v[1]) * DX
        PR = ((mi - ci) * u[0] + (mj - cj) * u[1]) * DX
        PE = ((mi - ci) * v[0] + (mj - cj) * v[1]) * DX
        length = float(pr.max() - pr.min())
        if length >= max(5000.0, 0.35 * float(PR.max() - PR.min())) and length >= 6 * float(pe.std()):
            break
    else:
        return None
    edges = np.arange(pr.min(), pr.max() + 400.0, 400.0)
    idx = np.digitize(pr, edges)
    xs, ys, hc = [], [], []
    for b in range(1, len(edges)):
        sel = idx == b
        if sel.sum() >= 3:
            xs.append(float(pr[sel].mean()))
            ys.append(float(np.median(pe[sel])))
            hc.append(float(hs[ii[sel], jj[sel]].max()))
    if len(xs) < 6:
        return None
    xs, ys = np.array(xs), np.convolve(np.pad(ys, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    n_end = min(4, len(xs) - 1)                              # end tangents over the last ~1.5 km
    s0 = (ys[n_end] - ys[0]) / max(xs[n_end] - xs[0], 1.0)
    s1 = (ys[-1] - ys[-1 - n_end]) / max(xs[-1] - xs[-1 - n_end], 1.0)
    f = np.interp(PR, xs, ys)
    f = np.where(PR < xs[0], ys[0] + s0 * (PR - xs[0]), np.where(PR > xs[-1], ys[-1] + s1 * (PR - xs[-1]), f))
    A = np.zeros(mk.shape, bool)
    A[mi[PE > f], mj[PE > f]] = True
    B = mk & ~A
    beyond = np.zeros(mk.shape, bool)                        # past the crest's ends (the way round):
    beyond[mi[(PR < pr.min()) | (PR > pr.max())], mj[(PR < pr.min()) | (PR > pr.max())]] = True
    if beyond.any():                                         # the side nearer by road, not the line
        la = R.run(np.where(A & ~beyond, 0.0, np.inf), mode="road")[1]
        lb = R.run(np.where(B & ~beyond, 0.0, np.inf), mode="road")[1]
        A = (A & ~beyond) | (beyond & np.where(np.isfinite(la) | np.isfinite(lb), la < lb, A))
        B = mk & ~A
    if min(A.sum(), B.sum()) < max(REGION_KM2 * 1e6 / (DX * DX), RIDGE_SHARE * mk.sum()):
        return None
    mid = np.zeros(mk.shape, bool)                            # lowland facing the middle of the ridge
    inner = (PR > pr.min() + 0.15 * length) & (PR < pr.max() - 0.15 * length) & (np.abs(PE - f) <= 4000)
    mid[mi[inner], mj[inner]] = True
    pa, pb = lowland_points(T, A & mid, 8), lowland_points(T, B & mid, 8)
    if len(pa) < 2 or len(pb) < 2:
        return None
    PB = np.array(pb)
    cross, within, road = [], [], False
    for c in pa:
        L = R.run(R.init_at([c]), mode="road")[1]
        for q, Lq in zip(pb, L[PB[:, 0], PB[:, 1]]):
            D = cdist(c, q)
            road |= bool(np.isfinite(Lq))
            if D <= 6000:
                cross.append(min(9.0, Lq / max(D, 1.0)) if np.isfinite(Lq) else 9.0)
        for q in pa:
            D = cdist(c, q)
            if 0 < D <= 6000 and np.isfinite(L[q]):
                within.append(L[q] / D)
    if not cross:
        return None
    dc, dw = float(np.median(cross)), float(np.median(within)) if within else 1.0
    crest = float(np.median(hc))
    if dc < RIDGE_DETOUR or crest < RIDGE_CREST:
        return None
    return (A, B), crest, dc, dw, road, ridge_open_level(T, R, A, B, crest, beyond)


def ridge_roads(T, R, mk):
    """Split a landmass by road lengths alone. Up to 32 lowland points
    (gentle, < 150 m, >= 1 km apart, farthest-point order; pockets reaching
    < 15 % of the others dropped) and their road lengths (grade <= 10 %,
    short bridges: over a pass or round the ridge's end); every pair of
    points as medoids splits the points by road length (>= 20 % a side),
    and the split with the largest gap between the median detour (road /
    straight, pairs < 6 km apart) across and within the sides wins - if it
    is >= RIDGE_DETOUR across and <= RIDGE_WITHIN within. Cells go to the
    medoid nearer by road (unreachable ones: the nearer side); kept when
    the smaller side has >= RIDGE_SHARE of the land and the border between
    the sides runs over high ground (RIDGE_CREST). Returns (side masks,
    crest height m, detour across, within, road between the sides) or
    None."""
    pts = lowland_points(T, mk, 32)
    if len(pts) < 6:
        return None
    P_ = np.array(pts)
    L = np.full((len(pts), len(pts)), np.inf)
    for a, c in enumerate(pts):
        L[a] = R.run(R.init_at([tuple(c)]), mode="road")[1][P_[:, 0], P_[:, 1]]
    L = np.minimum(L, L.T)
    keep = np.isfinite(L).mean(1) >= 0.15    # (pockets roads hardly reach are no side of anything)
    pts, P_, L = [p for p, k in zip(pts, keep) if k], P_[keep], L[keep][:, keep]
    K = len(pts)
    if K < 6:
        return None
    S = np.hypot(P_[:, None, 0] - P_[None, :, 0], P_[:, None, 1] - P_[None, :, 1]) * DX
    d = np.where(np.isfinite(L), L / np.maximum(S, 1.0), 9.0).clip(1.0, 9.0)
    near = (S <= 6000) & ~np.eye(K, dtype=bool)
    best = None
    for a in range(K):
        for b in range(a + 1, K):
            la = np.where(np.isfinite(L[:, a]), L[:, a], 1e9 + S[:, a])
            side = la <= np.where(np.isfinite(L[:, b]), L[:, b], 1e9 + S[:, b])
            if min(side.sum(), K - side.sum()) < max(3, 0.2 * K):
                continue
            cross, within = near & (side[:, None] != side[None, :]), near & (side[:, None] == side[None, :])
            if cross.any() and within.any():
                sc = (float(np.median(d[cross])), float(np.median(d[within])))
                if best is None or sc[0] - sc[1] > best[0][0] - best[0][1]:
                    best = (sc, a, b)
    if best is None or best[0][0] < RIDGE_DETOUR or best[0][1] > RIDGE_WITHIN:
        return None
    (dc, dw), a, b = best
    la = R.run(R.init_at([tuple(pts[a])]), mode="road")[1]
    lb = R.run(R.init_at([tuple(pts[b])]), mode="road")[1]
    A = mk & np.isfinite(la) & (la <= lb)
    B = mk & np.isfinite(lb) & (lb < la)
    if not (A.any() and B.any()):
        return None
    _, (ii, jj) = ndimage.distance_transform_edt(~(A | B), return_indices=True)
    rest = mk & ~A & ~B
    A |= rest & A[ii, jj]
    B = mk & ~A
    if min(A.sum(), B.sum()) < max(REGION_KM2 * 1e6 / (DX * DX), RIDGE_SHARE * mk.sum()):
        return None
    rim = ndimage.binary_dilation(A, structure=np.ones((3, 3))) & B
    crest = float(np.percentile(T.h[rim], 75)) if rim.any() else 0.0
    road = bool(np.isfinite(la[tuple(pts[b])]))                     # a road over the pass or round an end
    if crest < RIDGE_CREST:
        return None
    return (A, B), crest, dc, dw, road, ridge_open_level(T, R, A, B, crest)


def make_regions(T, R):
    """Interaction regions (islands theme, or several landmasses): each
    landmass of >= REGION_KM2 (smaller land: one 'islets' region), the big
    ones (>= RIDGE_KM2, islands theme) split along a dividing ridge
    (ridge_sides). Sets T.region (index + 1 into T.reg, 0 = water) and
    T.reg = [{id, name, kind, mass, km2, centre, mask, crest}]."""
    T.region = np.zeros(T.h.shape, np.int32)
    T.unit = T.mass_lab.astype(np.int64)
    T.ridges = {}                            # landmass -> dict(level, source, measured, crest)
    T.reg = []
    cnt = np.bincount(T.mass_lab.ravel(), minlength=int(T.mass_lab.max()) + 1) * DX * DX / 1e6
    cnt[0] = 0
    big = int(np.argmax(cnt))
    ci, cj = T.nc / 2, T.nc / 2

    def add(mask, kind, mass, name, crest=0.0):
        ii, jj = np.nonzero(mask)
        T.reg.append(dict(id=len(T.reg) + 1, name=name, kind=kind, mass=mass, km2=float(mask.sum() * DX * DX / 1e6),
                          centre=(int(ii.mean()), int(jj.mean())), mask=mask, crest=crest))
        T.region[mask] = len(T.reg)

    small = np.zeros(T.h.shape, bool)
    names = set()
    for k in np.argsort(-cnt, kind="stable"):
        if cnt[k] <= 0:
            break
        mk = T.mass_lab == k
        if cnt[k] < REGION_KM2:
            small |= mk
            continue
        ii, jj = np.nonzero(mk)
        c = (ii.mean(), jj.mean())
        volc = T.volcano[mk].mean() >= 0.25
        name = ("main island" if k == big else "volcano island" if volc
                else f"{compass(c[0] - ci, c[1] - cj)} island")
        if name in names:
            name += f" {len(T.reg) + 1}"
        names.add(name)
        split = ridge_sides(T, R, mk) if T.theme == "islands" and cnt[k] >= RIDGE_KM2 and (k == big or not volc) else None
        if split is None:
            add(mk, "volcano" if volc else "island", int(k), name)
            continue
        (A, B), crest, dc, dw, road, level = split
        info = (T.settings.get("ridge") or {}) if k == big else {}   # the generator's record: logged only,
        given = info.get("open_level")                                 # the router decides (no grade is
        T.ridges[int(k)] = dict(level=level, given=given, crest=crest)  # guaranteed)
        for side in (A, B):
            si, sj = np.nonzero(side)
            add(side, "side", int(k), f"{name} {compass(si.mean() - c[0], sj.mean() - c[1])} side", crest)
        T.unit[B] = int(T.unit.max()) + 1    # two road units: one street MST edge between them at most
        log(f"  {name}: dividing ridge (crest ~{crest:.0f} m) - road / straight across {dc:.1f}, within {dw:.1f}"
            + ("" if road else "; no road (grade <= 10 %) over or round it")
            + f"; open level {level} ({RIDGE_LEVELS[level]}, by our roads at <= 10 % / 18 %"
            + (f"; settings.json: open_level {given}" if given is not None else "")
            + "".join(f", {key} {val}" for key, val in info.items() if "grade" in key or "way_round" in key) + ")"
            + ("; no road over or round it: one street edge crosses it by design (ridge link), supply by ship"
               if level <= 1 else ""))
    if small.any():
        add(small, "islets", 0, "islets")
    pocket = road_pockets(T, R)              # road units: landmass x ridge side x road pocket
    key = np.where(T.wet, -1, T.unit.astype(np.int64) * 1000 + pocket)
    _, inv = np.unique(key.ravel(), return_inverse=True)
    T.unit = np.where(T.wet, 0, inv.reshape(key.shape) + 1)
    u = np.bincount(T.unit.ravel())
    u[0] = 0
    T.main_unit = int(np.argmax(u))
    for r in T.reg:
        r["worth"] = r["kind"] != "islets" and r["km2"] >= REGION_KM2
    log("  interaction regions: " + "; ".join(f"{r['name']} {r['km2']:.1f} km^2" for r in T.reg))


def road_pockets(T, R):
    """Road pockets: land a road (grade <= 10 %, short bridges) reaches from
    a town or village footprint, one label per connected pocket (pockets
    with < 0.3 km^2 of footprint and land no road reaches go to the nearest
    pocket). Steep spurs to the sea cut a coast into pockets; a street MST
    edge between two (no-road link) fails like a ridge link, and each
    pocket's towns must be connected among themselves."""
    fp = ((town_mask(T, 400, 600, 84, True) | village_mask(T, True)) & T.main).astype(bool)
    pocket = np.zeros(T.h.shape, np.int64)
    todo, k, sizes = fp.copy(), 0, {}
    while todo.any() and k < 60:
        c = np.unravel_index(int(np.argmax(todo)), todo.shape)
        reach = np.isfinite(R.run(R.init_at([c]), mode="road")[1]) & ~T.wet & (pocket == 0)
        reach[c] = True
        k += 1
        pocket[reach] = k
        sizes[k] = float((reach & fp).sum() * DX * DX / 1e6)
        todo &= ~reach
    for q, a in sizes.items():
        if a < 0.3:
            pocket[pocket == q] = 0
    big = [q for q, a in sizes.items() if a >= 0.3]
    if not big:
        return np.zeros(T.h.shape, np.int64)
    _, (ii, jj) = ndimage.distance_transform_edt(pocket == 0, return_indices=True)
    pocket = np.where(pocket > 0, pocket, pocket[ii, jj])
    if len(big) > 1:
        log(f"  road pockets (land roads at grade <= 10 % join; a landmass may hold several): {len(big)}, footprint km^2 "
            + ", ".join(f"{sizes[q]:.1f}" for q in big))
    return pocket


def region_of(T, c):
    """Region dict of a cell (water industries: None = the sea)."""
    k = int(T.region[c]) if hasattr(T, "region") else 0
    return T.reg[k - 1] if k > 0 else None


# --------------------------------------------------------------------------
# town sites

def town_mask(T, h_max, edge=None, shore=None, loose=False, anywhere=False, mesa_ok=False):
    """Cells whose town footprint should pass (16 m pre-check); anywhere:
    on any land, not only the town landmasses; mesa_ok: plateau tops too."""
    rough = T.disk("rough4", TOWN["r_fp"])
    dry = T.disk("land", TOWN["r_fp"])
    ms = T.dry_slope(TOWN["r_fp"])
    r_max, d_min, s_max = TOWN["loose"] if loose else (TOWN["rough"], TOWN["dry"], TOWN["slope"])
    return (T.land & (anywhere or T.main) & (T.slope < TOWN["flat_s"] + 0.01 * loose) & (rough <= r_max)
            & (dry >= d_min) & (ms < s_max) & (T.d_water >= (shore or TOWN["shore"])) & (T.h < h_max)
            & (T.d_head >= TOWN["head"]) & (T.d_edge >= (edge or TOWN["edge"])) & (T.zone != RANGE)
            & ((T.zone != MESA) | mesa_ok))


def village_mask(T, relaxed=False, anywhere=False):
    """Cells whose village footprint (TOWN village: 250 m) should pass."""
    V = TOWN["village"]
    r = V["r_fp"]
    r_max, d_min, s_max = V["relaxed"] if relaxed else (V["rough"], V["dry"], V["slope"])
    return (T.land & (anywhere or T.main) & (T.disk("rough4", r) <= r_max) & (T.disk("land", r) >= d_min)
            & (T.dry_slope(r) < s_max) & (T.h > 3) & (T.d_head >= TOWN["head"]) & (T.d_edge >= 600))


def town_quality(T):
    """Room to grow: flat footprint, open plain or valley, water access."""
    rough = T.disk("rough4", TOWN["r_fp"])
    plain = T.disk("flat4", 2000)
    acc = np.maximum(np.exp(-np.maximum(T.d_sea - 300, 0) / 1500), np.exp(-np.maximum(T.d_river - 150, 0) / 800))
    return (1 - rough) ** 2 * T.disk("land", TOWN["r_fp"]) * (0.3 + plain) * (0.55 + 0.45 * acc) * np.exp(-T.h / 300)


def snap(T, ok, tq, anchor, r_m, pref=None, tries=12, check=""):
    """Best town footprint within r_m of the anchor that passes the 4 m check
    (check: "" town, "village" / "village_r" a village footprint)."""
    i, j = anchor
    sl, d2 = window(T.h.shape, i, j, int(r_m / DX) + 1)
    s = tq[sl] * np.exp(-d2 / (0.75 * r_m) ** 2)
    if pref is not None:
        s = s * pref[sl]
    s = np.where(ok[sl] & (d2 <= r_m * r_m), s, -np.inf)
    for _ in range(tries):
        k = int(np.argmax(s))
        if not np.isfinite(s.flat[k]):
            return None
        a, b = divmod(k, s.shape[1])
        c = (a + sl[0].start, b + sl[1].start)
        if not site_check(T, *T.xy(*c), "town", check)[1]:
            return c
        block(s, a, b, 64.0)
    return None


def find_sites(T, R, rng):
    """Candidate town sites by geography. Returns a list of dicts
    {kind, ij, anchor, prio, size, note}."""
    ok_lo, ok_up = town_mask(T, TOWN["h_max"]), town_mask(T, TOWN["h_up"])
    tq = town_quality(T)
    tq = tq / max(1e-9, float(tq[ok_lo].max()) if ok_lo.any() else 1.0)
    sites = []
    nc = T.nc

    def add(kind, anchor, prio, note, ok=ok_lo, pref=None, r_m=None, size=None, check="", shore_road=False):
        c = snap(T, ok, tq, anchor, r_m or SITES[kind][4], pref, check=check)
        if c is None:
            return False
        if shore_road:                       # an island village needs a road (grade <= 10 %) to its shore
            L = R.run(R.init_at([c], 48.0), mode="road")[1]
            if not (L[R.shore] <= 3000).any():
                return False
        sites.append(dict(kind=kind, ij=c, anchor=anchor, prio=float(prio), note=note,
                          size=size or SITES[kind][3], q=float(tq[c])))
        if check:
            sites[-1]["check"] = check
        return True

    by_water = np.exp(-T.d_water / 500)
    rivers = T.theme != "islands"            # islands theme: no rivers, no river site types
    # river mouths: the river's last cell before the sea; where the bay
    # around is enclosed it is the head of the estuary = the lowest point a
    # bridge (<= 160 m of water) can cross the river
    seaf = T.sea.ravel()
    A = T.A.ravel()
    r = T.rec
    m = (r >= 0) & ~seaf
    m[m] = seaf[r[m]]
    outlet = m.reshape(T.h.shape)            # land cells draining straight into the sea
    cand = np.flatnonzero(m & (A >= 8.0))
    mouths = nms([divmod(int(k), nc) for k in cand], A[cand], 2000.0, 8) if rivers else []
    T.mouths = mouths
    a_main = mouths[0][1] if mouths else 1.0
    for rank, (c, a) in enumerate(mouths):
        encl = T.disk("land", 1500)[c]
        kind = "estuary" if encl >= 0.45 else "mouth"
        prio = SITES[kind][2] * (a / a_main) ** 0.35 * (1.25 if rank == 0 else 1.0)
        size = SITES[kind][3] * (1.2 if rank == 0 else 0.75 + 0.25 * (a / a_main) ** 0.5)
        add(kind, c, prio, f"{'main ' if rank == 0 else ''}river, {a:.0f} km^2", pref=by_water, size=size)
    # delta market town: on the flat delta plain of the main river, inland
    # of the coast, by a channel, away from the estuary town
    if mouths:
        c0 = mouths[0][0]
        d0 = dist_to([c0], T.h.shape)
        delta = ok_lo & (T.slope < 0.03) & (T.h < 8) & (d0 <= 7000) & (d0 >= 2500) & (T.d_sea >= 700)
        if delta.any():
            s = np.where(delta, T.disk("flat3", 1500) * np.exp(-d0 / 5000) * np.exp(-T.d_chan / 1000) * tq, -np.inf)
            add("delta", np.unravel_index(int(np.argmax(s)), s.shape), SITES["delta"][2], "main river delta plain",
                r_m=400.0)
    near_mouth = dist_to([c for c, _ in mouths], T.h.shape)
    # confluences: two streams of >= 3 km^2 meet on a valley floor
    cf = (T.top2 >= 3.0) & ~T.sea & (T.zone != RANGE) & (T.zone != MESA) & (T.h < TOWN["h_up"]) & (near_mouth > 1500)
    cells = np.argwhere(cf)
    for c, a in nms(cells, T.top2[cf], 1500.0, 10) if rivers else ():
        add("confluence", c, SITES["confluence"][2] * min(1.25, (a / 8.0) ** 0.25), f"tributary {a:.0f} km^2",
            ok=ok_up, pref=np.exp(-T.d_water / 400))
    # valley mouths: a stream from the hills enters the open plain
    open1 = T.disk("flat4", 1000)
    near_hills = ndimage.maximum_filter(T.relief, 2 * int(1000 / DX) + 1) >= 150
    q = (T.chan & (T.A >= 3.0) & (open1 >= 0.45) & near_hills & (T.up_relief >= 90)
         & (T.zone != RANGE) & (T.zone != MESA)).ravel()
    md = T.main_donor
    entry = q & ~np.where(md >= 0, q[np.maximum(md, 0)], False)
    cells = np.argwhere(entry.reshape(T.h.shape) & (near_mouth > 1500))
    if len(cells):
        val = T.A[cells[:, 0], cells[:, 1]] ** 0.4 * T.up_relief[cells[:, 0], cells[:, 1]] / 150
        for c, v in nms(cells, val, 1800.0, 10):
            add("valley", c, SITES["valley"][2] * min(1.2, 0.6 + 0.2 * v), f"from {T.up_relief[c]:.0f} m relief hills",
                ok=ok_up)
    # basins: inland flats ringed by hills; the town at the pole of the flat
    fl = ndimage.binary_opening(T.land & (T.slope < 0.04) & (T.d_sea >= 2500), iterations=2)
    lab, nl = ndimage.label(fl)
    if nl:
        area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        inner = ndimage.distance_transform_edt(fl)
        poles = ndimage.maximum_position(inner, lab, np.arange(1, nl + 1))
        encl = T.disk("hilly", 2500)
        for k, c in enumerate(poles, 1):
            if area[k] >= 1.0 and encl[c] >= 0.35 and T.zone[c] != MESA:
                add("basin", c, SITES["basin"][2] * min(1.3, (area[k] / 3) ** 0.25), f"{area[k]:.1f} km^2 basin",
                    ok=ok_up)
    # passes between major drainage basins; gateway towns at the foot of
    # each side, by road (grade <= 10 %) from the saddle
    T.passes = []
    b = T.basin
    keys, hs, loc = [], [], []
    for sl_a, sl_b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        la, lb = b[sl_a], b[sl_b]
        mm = (la != lb) & (la > 0) & (lb > 0)
        if not mm.any():
            continue
        ha, hb = T.h[sl_a][mm], T.h[sl_b][mm]
        lo_, hi_ = np.minimum(la[mm], lb[mm]), np.maximum(la[mm], lb[mm])
        ii, jj = np.nonzero(mm)
        keys.append(lo_ * 1000 + hi_)
        hs.append(np.maximum(ha, hb))
        loc.append(np.where(ha >= hb, ii * nc + jj, (ii + (sl_b[0].start or 0)) * nc + jj + (sl_b[1].start or 0)))
    if keys:
        keys, hs, loc = np.concatenate(keys), np.concatenate(hs), np.concatenate(loc)
        o = np.lexsort((hs, keys))
        first = np.r_[True, keys[o][1:] != keys[o][:-1]]
        rng_near = edt(T.zone == RANGE)
        for k in o[first]:
            if hs[k] < 120:
                continue
            c = divmod(int(loc[k]), nc)
            sides = (int(keys[k] // 1000), int(keys[k] % 1000))
            _, L, _, _ = R.run(R.init_at([c], 120.0))
            got = []
            for side in sides:
                m2 = ok_up & (b == side) & (L >= 500) & (L <= 7000) & (T.h <= hs[k] - 60)
                if m2.any():
                    s = np.where(m2, tq * np.exp(-L / 2500), -np.inf)
                    got.append(np.unravel_index(int(np.argmax(s)), s.shape))
            if len(got) < 2:          # not a road pass
                continue
            in_range = rng_near[c] <= 1500
            T.passes.append((c, float(hs[k]), in_range))
            for g in got:
                add("gateway", g, SITES["gateway"][2] * (1.15 if in_range else 0.8),
                    f"foot of the {hs[k]:.0f} m {'range' if in_range else 'hill'} pass", ok=ok_up)
    # karst river towns: flat floor among the towers, by the river
    K = T.zone == KARST
    if K.any() and rivers:
        Kd = ndimage.binary_dilation(K, iterations=int(400 / DX))
        near_r = (T.d_river <= 600) | (T.d_chan <= 300)
        s = np.where(ok_lo & Kd & near_r, tq * (0.2 + 10 * T.karst_density) * np.exp(-T.d_water / 600), -np.inf)
        for _ in range(3):
            k = int(np.argmax(s))
            if not np.isfinite(s.flat[k]):
                break
            c = divmod(k, nc)
            if add("karst", c, SITES["karst"][2], f"{T.karst_density[c] * 100:.0f}% towers around"):
                block(s, *c, 3000.0)
            else:
                block(s, *c, 300.0)
    # bay heads and coves: inner ends of sea arms (by sea route from the
    # open sea), not river mouths; fishing towns (ports are player-built)
    shore_sea = T.sea & (T.d_land <= 1.5 * DX)
    g = np.where(shore_sea, T.bay, 0.0)
    heads = shore_sea & (g >= ndimage.maximum_filter(g, 2 * int(1200 / DX) + 1) - 1e-6) & (g >= 800)
    cells = np.argwhere(heads & (near_mouth > 2000))
    if len(cells):
        for c, gd in nms(cells, g[heads & (near_mouth > 2000)], 2000.0, 12):
            kind = "bayhead" if gd >= 2000 else "cove"
            if (not add(kind, c, SITES[kind][2] * min(1.3, (gd / 2500) ** 0.3), f"{gd / 1000:.1f} km into the bay",
                        pref=np.exp(-T.d_sea / 600)) and not rivers):
                for check in ("village", "village_r"):   # islands: a fishing village where only a village fits
                    if add("fishing", c, SITES["fishing"][2], f"cove fishing village {gd / 1000:.1f} km into the bay",
                           ok=village_mask(T, check == "village_r") & (T.d_water >= TOWN["shore"]),
                           pref=np.exp(-T.d_sea / 400), r_m=700.0, check=check, shore_road=True):
                        break
    # karst-bay towns: on the mainland shore facing each island archipelago
    for k, arch in enumerate(T.archipelagos):
        d_a = edt(arch["mask"])
        coast = T.main & ~T.islands & (T.d_sea <= 400) & (d_a <= 5000)
        if not coast.any():
            continue
        pref = np.exp(-d_a / 2000) * np.exp(-T.d_sea / 700)
        cells = np.argwhere(coast)                       # a few anchors along the facing shore
        for c, v in nms(cells, -d_a[coast], 2000.0, 3):
            for ok_, r_ in ((ok_lo & ~T.islands, 1500.0), (ok_up & ~T.islands, 2500.0),
                            (town_mask(T, 400, 600, 84) & ~T.islands, 3000.0)):
                if add("islands", c, SITES["islands"][2] * float(np.exp(v / 4000)), f"faces {arch['n']} karst islands",
                       ok=ok_, pref=pref, r_m=r_):
                    break
    if not rivers:
        island_sites(T, add, ok_lo, ok_up, outlet)
    # generic coastal-plain, plain and hill-valley towns, spread over the
    # flats; looser height / edge / shore limits as fallbacks (islands: one
    # town per plain patch and the plateau-top town instead - no filler)
    if not rivers:
        plain_sites(T, add)
    noise = np.clip(1 + 0.15 * smooth_noise(T.h.shape, rng, 600), 0.6, 1.4) if rivers else None
    taken = np.zeros(T.h.shape, bool)
    for f, (h_max, edge, shore, loose) in () if not rivers else ((1.0, (TOWN["h_max"], None, None, False)), (0.75, (250, 800, None, False)),
                                           (0.55, (400, 600, 84, False)), (0.4, (400, 600, 84, True))):
        ok = town_mask(T, h_max, edge, shore, loose) & ~taken
        s = np.where(ok, tq * noise, -np.inf)
        st = "loose" if loose else ""
        picks, _ = pick(s, 80, 1100.0, lambda i, j: not site_check(T, *T.xy(i, j), "town", st)[1], tries=200)
        for c in picks:
            kind = ("upland" if loose else "coast" if T.d_sea[c] < 2000
                    else "upland" if T.zone[c] == HILLS or T.h[c] > 100 else "plain")
            sites.append(dict(kind=kind, ij=c, anchor=c, prio=f * SITES[kind][2] * (0.5 + 0.5 * float(tq[c])),
                              note=f"{T.d_sea[c] / 1000:.1f} km from the sea, h {T.h[c]:.0f} m"
                              + (", small (rougher footprint)" if loose else ""),
                              size=SITES[kind][3] * (0.8 if loose else 1.0), q=float(tq[c]), check=st))
            sl, d2 = window(T.h.shape, *c, int(1100 / DX) + 1)
            taken[sl] |= d2 <= 1100 ** 2
    if len(T.masses) > 1:
        mass_villages(T, sites, add)
    for k, s_ in enumerate(sites):
        s_["id"] = k
    return sites


def plain_sites(T, add):
    """Islands theme, towns on the plains (no filler): one near the centre
    (pole) of every flat patch (< 4 %, opened) of >= 0.8 km^2 on the town
    landmasses, one more per further 5 km^2 (>= 2.5 km apart) - a coastal
    plain town within 2 km of the sea, else a plain market town; and the
    plateau-top town (settings.json plateau_island_xy_m)."""
    fl = ndimage.binary_opening(T.land & T.main & (T.slope < 0.04), iterations=2)
    lab, nl = ndimage.label(fl)
    area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
    area[0] = 0
    for k in np.argsort(-area, kind="stable"):
        if area[k] < 0.8:
            break
        m = lab == k
        inner = np.where(m, ndimage.distance_transform_edt(m), 0.0)
        poles = []
        for _ in range(1 + int((area[k] - 0.8) // 5)):
            d = dist_to(poles, T.h.shape) if poles else np.full(T.h.shape, 1e9)
            sc = np.where(m & (d >= 2500), inner, -1.0)
            c = np.unravel_index(int(np.argmax(sc)), sc.shape)
            if sc[c] <= 0:
                break
            poles.append(c)
        for c in poles:
            kind = "coast" if T.d_sea[c] < 2000 else "plain"
            add(kind, c, SITES[kind][2] * min(2.0, (area[k] / 2.0) ** 0.4),
                f"centre of a {area[k]:.1f} km^2 {'coastal ' if kind == 'coast' else ''}plain", r_m=1200.0)
    xy = T.settings.get("plateau_island_xy_m")
    if xy:                                   # the tableland's top: a town up there (its own landmass)
        add("plateau", T.cell(*xy), SITES["plateau"][2], "on the tableland top",
            ok=town_mask(T, 600, 600, 84, mesa_ok=True), r_m=1500.0)


def necks(T, r_m=600.0, part_km2=1.0):
    """Isthmuses and tombolos: land narrower than 2 r_m (outside the opening
    of the land by a disk of r_m) that joins two broad parts of >= part_km2.
    Returns [(cell on the neck's middle, its width m)]."""
    land = ~T.wet
    broad = land & (edt(T.d_water > r_m) <= r_m + DX)
    lb, nb = ndimage.label(broad)
    area = np.bincount(lb.ravel(), minlength=nb + 1) * DX * DX / 1e6
    area[0] = 0
    lt, nt = ndimage.label(land & ~broad, structure=np.ones((3, 3)))
    out = []
    for k, sl in enumerate(ndimage.find_objects(lt), 1):
        sl = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in sl)
        mk = lt[sl] == k
        if mk.sum() < 6:
            continue
        ring = ndimage.binary_dilation(mk, iterations=2) & ~mk
        parts = np.unique(lb[sl][ring])
        if (area[parts[parts > 0]] >= part_km2).sum() < 2:
            continue
        ii, jj = np.nonzero(mk)                      # the neck cell nearest its centroid
        q = int(np.argmin((ii - ii.mean()) ** 2 + (jj - jj.mean()) ** 2))
        c = (int(ii[q]) + sl[0].start, int(jj[q]) + sl[1].start)
        out.append((c, 2 * float(T.d_water[c])))
    return out


def island_sites(T, add, ok_lo, ok_up, outlet):
    """Islands-theme town sites: harbour towns by the natural deep harbours,
    bay-head beach towns where a valley reaches a bay, isthmus towns on a
    tombolo or neck, volcano-flank villages (islet villages: mass_villages)."""
    for hb in T.harbours:                    # a town by the natural harbour (players build the port)
        add("harbour", hb, SITES["harbour"][2], "by the natural deep-water harbour",
            pref=np.exp(-T.d_harbour / 800) * np.exp(-T.d_sea / 500))
    # beach towns: a valley (>= 1 km^2) reaching the head of a bay or cove,
    # with some flat ground behind the beach
    bay = ndimage.maximum_filter(T.bay, 2 * int(300 / DX) + 1)
    encl, flat = T.disk("land", 1500), T.disk("flat4", 600)
    q = outlet & (T.A >= 1.0) & T.main & ((bay >= 500) | (encl >= 0.5)) & (flat >= 0.15)
    cells = np.argwhere(q)
    if len(cells):
        val = T.A[q] ** 0.3 * (0.5 + encl[q]) * (0.3 + flat[q])
        for c, v in nms(cells, val, 2000.0, 10):
            add("beach", c, SITES["beach"][2] * min(1.25, (T.A[c] / 3) ** 0.2),
                f"{T.A[c]:.1f} km^2 valley reaching a bay {bay[c] / 1000:.1f} km deep",
                pref=np.exp(-T.d_sea / 700), size=SITES["beach"][3] * min(1.2, (T.A[c] / 3) ** 0.15))
    for c, w in necks(T, 350.0, 0.25):       # tombolos and isthmuses (an islet tied on counts as a part)
        if T.main[c]:                        # a town on the neck (or by it), else a village on it
            note = f"on a {w:.0f} m wide isthmus joining two parts of the island"
            if not add("tombolo", c, SITES["tombolo"][2], note, ok=ok_up, pref=np.exp(-dist_to([c], T.h.shape) / 500),
                       r_m=800.0):
                for check in ("village", "village_r"):
                    if add("tombolo", c, SITES["tombolo"][2] * 0.5, note, ok=village_mask(T, check == "village_r"),
                           r_m=500.0, size=0.7, check=check):
                        break
    if T.volcano.any():                      # villages on the volcano's lower slopes
        d_v = edt(T.volcano)
        for check in ("village", "village_r"):
            ok = (village_mask(T, check == "village_r") & (d_v <= 800) & (T.h >= 25) & (T.h <= 450)
                  & (T.d_water >= 150) & (T.zone != MESA))
            cells = np.argwhere(ok)
            if not len(cells):
                continue
            val = (1 - T.disk("rough4", TOWN["village"]["r_fp"])[ok]) * np.exp(-np.abs(T.h[ok] - 150) / 200)
            got = sum(add("volcano", c, SITES["volcano"][2], f"lower slopes of the volcano, h {T.h[c]:.0f} m", ok=ok,
                          check=check, shore_road=True) for c, _ in nms(cells, val, 2500.0, 3))
            if got:
                break


def mass_villages(T, sites, add):
    """Villages on the town landmasses other than the main one that have no
    town site: islet fishing villages, and on a bigger island too rough for
    a town a fishing village by the shore (or an upland village inland)."""
    have = {int(T.mass_lab[s["ij"]]) for s in sites}
    rough = 1 - T.disk("rough4", TOWN["village"]["r_fp"])
    for k, ms in T.masses.items():
        if ms["kind"] == "main" or k in have:
            continue
        on = T.mass_lab == k
        for check in ("village", "village_r"):
            ok = village_mask(T, check == "village_r") & on & (T.d_water >= TOWN["shore"])
            cells = np.argwhere(ok)
            if not len(cells):
                continue
            val = (np.exp(-T.d_sea / 800) * rough)[ok]
            got = 0
            for c, _ in nms(cells, val, 2500.0, 1 if ms["kind"] == "islet" else 3):
                kind = "islet" if ms["kind"] == "islet" else "fishing" if T.d_sea[c] <= 800 else "village"
                got += add(kind, c, SITES[kind][2] * min(1.2, ms["km2"] ** 0.2) if kind == "islet" else SITES[kind][2],
                           f"{ms['km2']:.1f} km^2 {'islet' if kind == 'islet' else 'island, too rough for a town'}",
                           ok=ok, check=check, shore_road=True)
            if got:
                break


EXTRA = dict(q_min=0.35,         # extra villages (--target): lowest site quality (0-1) that is still logical
             q_good=0.55,        # ... below this (or a rougher footprint) the site is marginal:
             spacing=1500.0,     # ... >= this from every settlement (Chaoshan: villages 1.5 km apart),
             marginal=2000.0,    # ... marginal ones >= this
             grid=1500.0,        # candidates: at most one per type within this
             spread=(1500.0, 4000.0),   # ranked by the gap they fill: x0.1 at the first distance to the
                                        # nearest settlement, rising to x1 at the second ...
             eff_min=0.3)        # ... and taken only from this effective priority (type prio x quality x
                                 # gap): no packing - a fishing village >= ~1.8 km from the next
                                 # settlement, an upland village >= ~2.7 km


def extra_sites(T, avoid=(), gap=0.0):
    """Candidate extra villages for a settlement target (--target): the
    best small logical sites, >= gap from the settlements avoid (cells),
    each a 250 m village footprint (TOWN village;
    the relaxed footprint counts as rougher) on town land, >= 120 m from
    water. Quality q (0-1) = footprint smoothness x room (flat ground within
    600 m) x the type's own measure:
      fishing   coastal fishing village: by the shore (<= 600 m from the
                sea, <= 40 m up), sheltered coasts (land around) first;
      vvillage  valley-mouth village: where a valley (>= 0.4 km^2, hills
                behind) opens onto the coast or a plain - water and a fan;
      pvillage  plain village: the inner part of a flat patch (< 4 %,
                >= 0.4 km^2);
      village   upland village: a valley floor by a stream or a flat shelf
                in the hills (15-700 m up).
    Returns site dicts (kind, ij, prio, q, size, check, note)."""
    V = TOWN["village"]
    r = V["r_fp"]
    room = (1 - T.disk("rough4", r)) ** 2 * (0.4 + 0.6 * np.clip(T.disk("flat4", 600) / 0.6, 0, 1))
    hilly = ndimage.maximum_filter(T.relief, 2 * int(1000 / DX) + 1) >= 100
    shelter = np.clip(T.disk("land", 1500) / 0.6, 0, 1)
    # valley mouths: a stream from the hills reaching the sea, or entering a plain
    seaf, rec = T.sea.ravel(), T.rec
    out_m = (rec >= 0) & ~seaf
    out_m[out_m] = seaf[rec[out_m]]
    out_m = out_m.reshape(T.h.shape) & (T.A >= 0.4)
    q = ((T.A >= 0.5) & ~T.sea & (T.disk("flat4", 600) >= 0.35)).ravel()
    md = T.main_donor
    entry = (q & ~np.where(md >= 0, q[np.maximum(md, 0)], False)).reshape(T.h.shape)
    am = (out_m | entry) & hilly & (T.up_relief >= 40) & T.main
    if am.any():
        dv, ind = ndimage.distance_transform_edt(~am, return_indices=True)
        a_at = T.A[ind[0], ind[1]]
        vm = np.clip((a_at / 1.5) ** 0.3, 0, 1) * np.exp(-(dv * DX / 350.0) ** 2)
    else:
        a_at, vm = np.zeros(T.h.shape), np.zeros(T.h.shape)
    # plain patches
    fl = ndimage.binary_opening(T.land & T.main & (T.slope < 0.04), iterations=2)
    lab, nl = ndimage.label(fl)
    area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
    area[0] = 0
    inner = ndimage.distance_transform_edt(fl) * DX
    pa = area[lab]
    pv = np.where((pa >= 0.4) & fl, np.clip((pa / 1.5) ** 0.3, 0, 1) * np.clip(inner / 150.0, 0, 1), 0.0)
    up = np.where(((T.zone == HILLS) | (T.zone == RANGE)) & (T.h > 15) & (T.h < V["h_max"]),
                  (0.4 + np.exp(-T.d_chan / 300.0)) / 1.4 * (0.6 + 0.4 * np.clip(T.h / 300.0, 0, 1)), 0.0)
    types = {"fishing": np.where((T.d_sea <= 600) & (T.h <= 40), (0.5 + 0.5 * shelter)
                                 * np.exp(-np.maximum(T.d_sea - 150, 0) / 450.0), 0.0),
             "vvillage": vm, "pvillage": pv, "village": up}
    out = []
    d_avoid = dist_to(list(avoid), T.h.shape) if len(avoid) else None
    for kind, val in types.items():
        for check in ("village", "village_r"):
            ok = (village_mask(T, check == "village_r") & T.main & (T.d_water >= TOWN["shore"]) & (T.zone != MESA)
                  & (val > 0))
            sc = np.where(ok, room * val * (0.75 if check == "village_r" else 1.0), -np.inf)
            sc[sc < EXTRA["q_min"]] = -np.inf
            if len(avoid):
                sc[d_avoid < gap] = -np.inf
            picks, _ = pick(sc, 60, EXTRA["grid"], lambda i, j: not site_check(T, *T.xy(i, j), "town", check)[1],
                            tries=150)
            for c in picks:
                if any(o["kind"] == kind and cdist(o["ij"], c) < EXTRA["grid"] for o in out):
                    continue
                qv = float(sc[c])
                if kind == "fishing":
                    note = (f"coastal fishing village, {T.d_sea[c]:.0f} m from the shore, "
                            f"{T.disk('land', 1500)[c] * 100:.0f}% land within 1.5 km")
                elif kind == "vvillage":
                    note = (f"where a {a_at[c]:.1f} km^2 valley opens onto the "
                            f"{'coast' if T.d_sea[c] <= 800 else 'plain'}")
                elif kind == "pvillage":
                    note = f"on a {pa[c]:.1f} km^2 plain patch"
                else:
                    note = (f"{'upper valley' if T.d_chan[c] <= 300 else 'hill shelf'}, h {T.h[c]:.0f} m, "
                            f"{T.d_sea[c] / 1000:.1f} km from the sea")
                out.append(dict(kind=kind, ij=c, anchor=c, prio=SITES[kind][2] * qv, q=qv, size=SITES[kind][3],
                                check=check, gapfill=True, extra=True,
                                note=note + f", quality {qv:.2f}" + (", rougher footprint" if check == "village_r"
                                                                       else "")))
    return out


def pick(score, n, spacing, accept, repel=0.0, tries=400):
    """Greedy: best cell that passes accept(i, j) (the 4 m check), block
    `spacing` around it (and damp the score within `repel` metres), repeat.
    Returns the picks and the number of cells that failed the check."""
    s, pts, fails = score.copy(), [], 0
    while len(pts) < n:
        k = int(np.argmax(s))
        if not s.flat[k] > 0:
            break
        i, j = divmod(k, s.shape[1])
        if not accept(i, j):
            fails += 1
            block(s, i, j, 48.0 if fails < 100 else 120.0)
            if fails > tries:
                break
            continue
        pts.append((i, j))
        if repel:
            sl, d2 = window(s.shape, i, j, int(math.ceil(2 * repel / DX)))
            s[sl] *= 1.0 - 0.6 * np.exp(-d2 / repel ** 2)
        block(s, i, j, spacing)
    return pts, fails


TYPE_ORDER = ["estuary", "delta", "mouth", "islands", "basin", "karst", "gateway", "confluence", "valley",
              "bayhead", "cove"]
TYPE_ORDER_ISL = ["harbour", "beach", "plateau", "islands", "basin", "gateway", "valley", "bayhead", "volcano",
                  "islet", "cove", "tombolo", "fishing"]   # (an isthmus at a tip after the main sites)


class TownPicker:
    """Sites are added best first - one of each type, every karst-bay town,
    then by priority with diversity and spread - and each is kept only if
    the editor's street MST of the towns so far still passes edge_check on
    every edge (towns across a wide bay or behind a ridge from their nearest
    neighbour are skipped). Among the next few candidates the one adding the
    fewest low-bank / long water crossings wins. Spacing >= TOWN spacing,
    relaxed to min_spacing when short of sites. gap_fill() later adds small
    towns in land still free (after the industries are placed). Several
    town landmasses: each gets its best site that fits after the type pass;
    MST edges between landmasses are sea links (skipped by the editor), and
    a site that makes the MST link two towns of one landmass across the sea
    (an extra sea link: mst_split) does not fit."""

    def __init__(self, T, R, sites, avoid=()):
        self.T, self.R, self.sites, self.avoid = T, R, sites, list(avoid)
        self.cache, self.chosen, self.skipped = {}, [], set()

    def free(self, s, sel, sp):
        return (all(cdist(s["ij"], t["ij"]) >= sp for t in sel)
                and all(cdist(s["ij"], a) >= 1300.0 for a in self.avoid))

    def eff(self, s, sel):
        same = sum(t["kind"] == s["kind"] for t in sel)
        dn = min((cdist(s["ij"], t["ij"]) for t in sel), default=9e9)
        e = s["prio"] * 0.78 ** same * (0.55 + 0.45 * min(1.0, dn / 5000.0))
        M = self.T.masses
        if len(M) > 1:                       # share the towns out by land: damp a landmass past 1.5 x its share
            k = int(self.T.mass_lab[s["ij"]])
            have = sum(int(self.T.mass_lab[t["ij"]]) == k for t in sel)
            if k in M and have + 1 > 1.5 * M[k]["km2"] / sum(m["km2"] for m in M.values()) * (len(sel) + 1) + 1:
                e *= 0.5
        return e

    def check(self, a, b):
        key = (min(a["id"], b["id"]), max(a["id"], b["id"]))
        if key not in self.cache:
            self.cache[key] = link_check(self.T, self.R, a["ij"], b["ij"])
        return self.cache[key]

    def evaluate(self, sel):
        """(failing road edges + extra sea links, warnings), edges, checks."""
        edges = prim_mst([s["ij"] for s in sel])
        res = [self.check(sel[a], sel[b]) for a, b in edges]
        bad = (sum(not r["ok"] and not r.get("sea") for r in res)
               + mst_split(self.T, [s["ij"] for s in sel], res, edges))
        warn = sum(r["warn"] for r in res)
        sealed = sum(v["level"] <= 1 for v in getattr(self.T, "ridges", {}).values())
        if hasattr(self.T, "ridges"):        # (interaction regions) one ridge link per sealed ridge by design;
            bad += max(0, sum(bool(r.get("by_design")) for r in res) - sealed)   # every other edge the editor
            bad += sum(bool(r.get("ridge")) and not r.get("by_design") for r in res)   # tries must be buildable
        return (bad, warn), edges, res

    def fits(self, s):
        return self.evaluate(self.chosen + [s])[0][0] == 0 and self.landing(s)

    def landing(self, s):
        """A town off the main landmass needs a road (grade <= 10 %) to its
        shore within 3 km: ships are its only link (with several landmasses)."""
        T = self.T
        if not self.R.ship or int(units(T)[s["ij"]]) == getattr(T, "main_unit", -1) or (
                not hasattr(T, "main_unit") and T.masses.get(int(T.mass_lab[s["ij"]]), {}).get("kind") == "main"):
            return True
        if "landing" not in s:
            L = self.R.run(self.R.init_at([s["ij"]], 48.0), mode="road")[1]
            s["landing"] = bool((L[self.R.shore] <= 3000).any())
        return s["landing"]

    def next_town(self, sp, k=3):
        """Of the first k free sites (by effective priority) that keep every
        MST edge passing, the one with the fewest crossing warnings."""
        sel = self.chosen
        cs = sorted((s for s in self.sites if s not in sel and self.free(s, sel, sp)), key=lambda s: -self.eff(s, sel))
        ok = []
        for s in cs:
            sc, _, _ = self.evaluate(sel + [s])
            if sc[0] == 0 and self.landing(s):
                ok.append((sc[1], len(ok), s))
                if len(ok) >= k:
                    break
            else:
                self.skipped.add(s["id"])
        return min(ok, key=lambda o: (o[0], o[1]))[2] if ok else None

    def choose(self, n):
        for sp in THEME_SPACING.get(self.T.theme, {}).get("town", (TOWN["spacing"], TOWN["min_spacing"])):
            if len(self.chosen) >= n:
                break
            if self.chosen:
                log(f"  towns: spacing relaxed to {sp:.0f} m")
            else:
                T = self.T
                for kind in (TYPE_ORDER_ISL if T.theme == "islands" else TYPE_ORDER) + ["islands"] * 3:
                    cs = sorted((s for s in self.sites if s["kind"] == kind and s not in self.chosen
                                 and self.free(s, self.chosen, sp)), key=lambda s: -s["prio"])[:3]
                    for s in cs:
                        if len(self.chosen) < n and self.fits(s):
                            self.chosen.append(s)
                            break
                # every town landmass (islets apart: they compete by priority) gets a town, and with
                # interaction regions every region on one (both sides of a dividing ridge)
                if getattr(T, "reg", None):
                    lab = T.region
                    units = [r["id"] for r in sorted(T.reg, key=lambda r: -r["km2"]) if r["worth"]
                             and r["mass"] in T.masses and T.masses[r["mass"]]["kind"] != "islet"]
                else:
                    lab = T.mass_lab
                    units = sorted((k for k in T.masses if T.masses[k]["kind"] != "islet" and len(T.masses) > 1),
                                   key=lambda k: -T.masses[k]["km2"])
                for k in units:
                    if any(lab[s["ij"]] == k for s in self.chosen):
                        continue
                    cs = sorted((s for s in self.sites if lab[s["ij"]] == k and s not in self.chosen
                                 and self.free(s, self.chosen, sp)), key=lambda s: -self.eff(s, self.chosen))[:6]
                    for s in cs:
                        if len(self.chosen) < n and self.fits(s):
                            self.chosen.append(s)
                            break
            while len(self.chosen) < n:
                s = self.next_town(sp)
                if s is None:
                    break
                self.chosen.append(s)
        return list(self.chosen)

    def gap_fill(self, n, keep_off=(), gap=1000.0):
        """Small towns on footprints still free: >= min_spacing from towns,
        >= gap from the cells keep_off (industries), MST still passing."""
        T, new = self.T, []
        tq = town_quality(T)
        pts = list(keep_off) + self.avoid
        off = dist_to(pts, T.h.shape) if pts else None
        if T.theme == "islands":                # only upland villages on shelves and spurs, no filler
            return self.villages(min(n, len(self.chosen) + VILLAGES_ISL), off, gap)
        new += self.villages(n, off, gap)
        for st, ok in (("", town_mask(T, 400, 600, 84)), ("loose", town_mask(T, 400, 600, 84, True))):
            while len(self.chosen) < n:
                m = ok & (dist_to([s["ij"] for s in self.chosen], T.h.shape) >= TOWN["min_spacing"])
                if off is not None:
                    m &= off >= max(gap, 1300.0 if not keep_off else gap)
                picks, _ = pick(np.where(m, tq, -np.inf), 12, TOWN["min_spacing"],
                                lambda i, j: not site_check(T, *T.xy(i, j), "town", st)[1], tries=150)
                added = False
                for c in picks:
                    kind = "coast" if T.d_sea[c] < 2000 else "upland" if T.zone[c] == HILLS or T.h[c] > 100 else "plain"
                    s = dict(kind=kind if not st else "upland", ij=c, anchor=c, prio=0.5, size=0.75,
                             q=float(tq[c]), check=st, id=len(self.sites), gapfill=True,
                             note=f"gap fill, {T.d_sea[c] / 1000:.1f} km from the sea, h {T.h[c]:.0f} m"
                             + (", rougher footprint" if st else ""))
                    self.sites.append(s)
                    if self.fits(s):
                        self.chosen.append(s)
                        new.append(s)
                        added = True
                        break
                    self.skipped.add(s["id"])
                if not added:
                    break
        return new

    def villages(self, n, off=None, gap=1000.0):
        """Small villages up the rivers and on mountain shelves: a 250 m
        footprint on a valley floor by a stream (or a flat shelf) in the
        hills or the range, spread into the uplands far from the towns,
        each >= 1.5 km from every settlement, MST still passing. Only
        where such a site exists; n is a cap, not a target. When short, a
        second pass allows a slightly rougher footprint (V["relaxed"])."""
        T, V, new = self.T, TOWN["village"], []
        r = V["r_fp"]
        rough, dry, ms = T.disk("rough4", r), T.disk("land", r), T.dry_slope(r)
        for check, (r_max, d_min, s_max) in (("village", (V["rough"], V["dry"], V["slope"])),
                                              ("village_r", V["relaxed"])):
            ok = (T.land & T.main & ((T.zone == HILLS) | (T.zone == RANGE)) & (T.h < V["h_max"]) & (T.h > 15)
                  & (rough <= r_max) & (dry >= d_min) & (ms < s_max) & (T.d_water >= 150)
                  & (T.d_head >= TOWN["head"])
                  & (T.d_edge >= 600) & (T.zone != MESA))
            if off is not None:
                ok &= off >= gap
            valley = np.exp(-T.d_chan / 300.0)                       # by a stream (upper course) ...
            shelf = (1.0 - rough) ** 2                               # ... or a flat shelf
            while len(self.chosen) < n:
                d_t = dist_to([s["ij"] for s in self.chosen], T.h.shape)
                m = ok & (d_t >= (2500.0 if T.theme == "islands" else V["spacing"]))
                score = np.where(m, (0.4 + valley) * shelf * np.clip(d_t / 4000.0, 0.3, 1.0)
                                 * (0.6 + 0.4 * np.clip(T.h / 300.0, 0.0, 1.0)), -np.inf)
                picks, _ = pick(score, 10, V["spacing"],
                                lambda i, j: not site_check(T, *T.xy(i, j), "town", check)[1], tries=150)
                added = False
                for c in picks:
                    where = (("upper valley" if T.theme == "islands" else "upper course") if T.d_chan[c] <= 300
                             else "mountain shelf")
                    s = dict(kind="village", ij=c, anchor=c, prio=0.4, size=V["size"], q=float(shelf[c]),
                             check=check, id=len(self.sites), gapfill=True,
                             note=f"{where}, h {T.h[c]:.0f} m, {T.d_sea[c] / 1000:.1f} km from the sea"
                             + (", rougher footprint" if check == "village_r" else ""))
                    self.sites.append(s)
                    if self.fits(s):
                        self.chosen.append(s)
                        new.append(s)
                        added = True
                        break
                    self.skipped.add(s["id"])
                if not added:
                    break
        return new

    def extras(self, cands, target, cap, high=None):
        """Settlement target: adds the best extra village sites (extra_sites)
        until target settlements (never past cap). Effective priority = type
        priority x quality x the gap it fills (EXTRA spread: distance to the
        nearest settlement), damped per extra of the same type already taken
        (diversity); each >= EXTRA spacing from every settlement (marginal
        sites - low quality or a rougher footprint - EXTRA marginal), the
        street MST still passing. When no single site keeps the MST passing
        (a new site can pull an edge across a bay or the ridge that a second
        site, a chain along the coast, would avoid), the best pair of the
        top sites that passes together is added, if that stays <= high
        (the highest accepted count). Returns the sites added."""
        new, T = [], self.T
        high = min(cap, high or target)
        for s in cands:
            s["id"] = len(self.sites)
            self.sites.append(s)

        good, marginal = THEME_SPACING.get(T.theme, {}).get("extra", (EXTRA["spacing"], EXTRA["marginal"]))

        def gap(s):
            return marginal if s["q"] < EXTRA["q_good"] or s["check"] != "village" else good

        def eff(s):
            dn = min((cdist(s["ij"], t["ij"]) for t in self.chosen), default=9e9)
            same = sum(t["kind"] == s["kind"] for t in new)
            a, b = EXTRA["spread"]
            return s["prio"] * 0.7 ** same * (0.1 + 0.9 * float(np.clip((dn - a) / (b - a), 0.0, 1.0)))

        while len(self.chosen) < min(target, cap):
            order = sorted((s for s in cands if s not in self.chosen and self.free(s, self.chosen, gap(s))
                            and eff(s) >= EXTRA["eff_min"]), key=lambda s: -eff(s))
            got = next((s for s in order if self.fits(s)), None)
            if got is not None:
                self.chosen.append(got)
                new.append(got)
                continue
            if len(self.chosen) + 2 > high:
                break
            top, pair = order[:16], None
            pairs = sorted(((a, b) for k, a in enumerate(top) for b in top[k + 1:]
                            if cdist(a["ij"], b["ij"]) >= max(gap(a), gap(b))), key=lambda p: -eff(p[0]) - eff(p[1]))
            for a, b in pairs:
                if self.evaluate(self.chosen + [a, b])[0][0] == 0 and self.landing(a) and self.landing(b):
                    pair = (a, b)
                    break
            if pair is None:
                for s in order:              # why the sites still free and worth it were not taken
                    self.skipped.add(s["id"])
                    sel = self.chosen + [s]
                    _, edges, res = self.evaluate(sel)
                    why = [f"{T.xy(*sel[e[0]]['ij'])}-{T.xy(*sel[e[1]]['ij'])} {'; '.join(r['why'])}"
                           for e, r in zip(edges, res) if (not r["ok"] and not r.get("sea"))
                           or (r.get("ridge") and not r.get("by_design"))]
                    log(f"  extra {SITES[s['kind']][0]} at {T.xy(*s['ij'])} not taken: street MST edge "
                        + (" / ".join(why) if why else "split (a landmass's towns not connected)"))
                break
            self.chosen += list(pair)
            new += list(pair)
        return new

    def report(self, n):
        sk = self.skipped - {s["id"] for s in self.chosen}
        if sk:
            log(f"  towns: {len(sk)} candidate sites skipped - their street connection would fail")
        if len(self.chosen) < n:
            log(f"  towns: only {len(self.chosen)}/{n} sites - not enough flat, dry, connected land "
                f"{TOWN['min_spacing'] / 1000:.1f} km apart (footprint {TOWN['r_fp']:.0f} m)")

    def result(self):
        return mst_checks(self.T, self.R, [s["ij"] for s in self.chosen])


def label_island_towns(T, chosen):
    """An archipelago without a karst-bay town: the nearest chosen town on
    the facing shore (<= 1.5 km from the sea, <= 4 km from the islands)
    takes that role and label, if it is a generic coastal or plain town."""
    for arch in T.archipelagos:
        if any(s["kind"] == "islands" and arch["n"] and f"faces {arch['n']} " in s["note"] for s in chosen):
            continue
        d = edt(arch["mask"])
        cs = [s for s in chosen if s["kind"] in ("coast", "plain", "upland") and d[s["ij"]] <= 4000
              and T.d_sea[s["ij"]] <= 1500]
        if cs:
            s = min(cs, key=lambda s: d[s["ij"]])
            s["kind"] = "islands"
            s["note"] = f"faces {arch['n']} karst islands ({d[s['ij']] / 1000:.1f} km)"
            s["size"] = max(s["size"], SITES["islands"][3] * 0.9)


def make_towns(T, chosen, rng, names=None):
    """Sizes by site type and room to grow; names (largest get MAJOR names;
    names = the pool of an earlier call, to add more towns)."""
    cap = T.disk("flat4", 1500)
    raw = np.array([cap[s["ij"]] for s in chosen])
    rank = np.empty(len(chosen))
    rank[np.argsort(-raw)] = np.arange(len(chosen)) / max(1, len(chosen) - 1)
    towns = []
    for s, q in zip(chosen, rank):
        mean = s["size"] * (1.12 - 0.24 * q)
        sf = np.clip(mean * np.exp(rng.normal(0, 0.1, 3)), 0.6, 3.2)
        x, y = T.xy(*s["ij"])
        towns.append(dict(ij=s["ij"], x=x, y=y, size=[round(float(v), 2) for v in sf], kind=s["kind"],
                          note=s["note"], coastal=bool(T.d_sea[s["ij"]] < 2000), check=s.get("check", "")))
    major0, names0, spare = NAME_SETS.get(T.theme, NAME_SETS["ria_coast"])
    if names is None:
        pool = list(dict.fromkeys(names0))
        rng.shuffle(pool)
        names = (pool, list(major0))
    pool, major = names
    for k, t in enumerate(sorted(towns, key=lambda t: -sum(t["size"]))):
        if sum(t["size"]) / 3 >= 1.8 and major:
            t["name"] = major.pop(0)
        else:
            t["name"] = pool.pop() if pool else major.pop(0) if major else f"{spare} {k}"
    return towns, names


def raw_potential(T):
    """Per raw type: distance (m) from every cell to the nearest site its
    terrain rule allows (relax level 1, a province it suits, on the mainland
    or on open water)."""
    out = {}
    for tag in sorted({t for groups in DEMAND_RAW.values() for g in groups for t in g}):
        spec = INDUSTRIES[tag]
        ok = np.isfinite(RULES[spec["rule"]](T, spec, 1)) & (T.d_edge >= EDGE_GAP)
        ok &= T.sea if spec["water"] else (T.main & (np.asarray(zone_weight(T, spec["rule"])) > 0))
        out[tag] = edt(ok) if ok.any() else np.full(T.h.shape, 1e9)
    return out


def specialise(T, R, towns):
    """Island specialisation: a home region for the land raw resources
    (forest, quarry, clay pit, oil well; farms and livestock too on a
    volcano island's soil) - where the terrain allows them (km^2 of their
    rule, on town land or, in a region without towns, island land with a
    road to its shore within 3 km), more
    so in hilly regions (forest, quarry, oil) or flat ones (clay, farms),
    seldom in the core region (the one with the most towns: it imports),
    and spread over the regions (each assignment damps that region 0.6x).
    Their chains then run between regions. Returns {tag: region id}."""
    regs = [r for r in T.reg if r["worth"] or r["kind"] == "islets"]
    if len(regs) < 2:
        return {}
    nt = {r["id"]: sum(int(T.region[t["ij"]]) == r["id"] for t in towns) for r in regs}
    core = max(regs, key=lambda r: (nt[r["id"]], r["km2"]))["id"]
    hilly = (T.zone == HILLS) | (T.zone == RANGE) | (T.zone == MESA)
    isl = T.islands & (R.run(np.where(R.shore & T.islands, 0.0, np.inf), mode="road")[1] <= 3000)
    score = {}
    off = getattr(T, "off", set()) | getattr(T, "stand_in", set())   # (types the economy lacks or only stands in)
    types = [t for t in ("quarry", "forest", "oil_well", "clay_pit", "farm", "livestock_farm") if t not in off]
    for tag in types:
        spec = INDUSTRIES[tag]
        ok = (np.isfinite(RULES[spec["rule"]](T, spec, 1)) & (T.d_edge >= EDGE_GAP)
              & (np.asarray(zone_weight(T, spec["rule"])) > 0))
        for r in regs:
            if tag in ("farm", "livestock_farm") and r["kind"] != "volcano":
                continue                     # farms stay by their towns, except on volcanic soil
            a = (r["mask"] & ok & (T.main if nt[r["id"]] else isl)).sum() * DX * DX / 1e6
            if a < (1.0 if spec["rule"] in FIELD_RULES else 0.3):
                continue
            f = min(a, 5.0) ** 0.5
            if tag in ("forest", "quarry", "oil_well"):
                f *= 0.5 + float(hilly[r["mask"]].mean())
            else:
                f *= 0.5 + 2 * float(T.flat[r["mask"]].mean())
            if r["kind"] == "volcano":       # volcanic soil and rock, no oil
                f *= 0.3 if tag in ("oil_well", "clay_pit") else 2.0
            if r["id"] == core:
                f *= 0.35
            score[tag, r["id"]] = f
    home, load = {}, {}
    for tag in types:
        cs = [(f * 0.6 ** load.get(rid, 0), rid) for (t, rid), f in score.items() if t == tag]
        if cs:
            home[tag] = max(cs)[1]
            load[home[tag]] = load.get(home[tag], 0) + 1
    if home:
        log("  specialisation (home region of the raw resources): "
            + ", ".join(f"{t} -> {T.reg[k - 1]['name']}" for t, k in home.items())
            + f"; core (imports) {T.reg[core - 1]['name']}")
    return home


def demand_needs(T, towns, rng, economy, home=None):
    """Start needs as the game gives them (1 commercial + 1 industrial,
    tier 0, balanced across the towns: the game picks the least common
    cargo), chosen so each chain can be supplied near the town: weight =
    balance x how close the terrain allows the chain's raw supply (one of
    each DEMAND_RAW group within ~5 km). Karst-bay towns are fishing towns.
    home (interaction regions): a cargo whose raw input has its home region
    elsewhere weighs CROSS_W more (supplied by ship / round the ridge)."""
    dist = raw_potential(T)
    req = ECON_REQ[economy]
    count = {}
    for t in sorted(towns, key=lambda t: -sum(t["size"])):
        t["needs"] = {}
        for cat in ("com", "ind"):
            opts = [c for c, (k, tier, _) in sorted(TOWN_CARGOS.items())
                    if k == cat and tier == 0 and c in req and c in DEMAND_RAW and c not in ECONOMY_HIDDEN[economy]]
            if not opts:
                continue
            top = max([count.get(c, 0) for c in opts] + [0])
            w = []
            for c in opts:
                pot = min(max(float(np.exp(-(max(0.0, dist[r][t["ij"]] - 1500.0) / 5000.0) ** 2)) for r in g)
                          for g in DEMAND_RAW[c])
                bias = (1.6 if t["coastal"] else 0.5) if c == "fish" else (0.8 if t["coastal"] else 1.3) \
                    if c == "vegetables" else 1.0
                if home and any(home.get(r) not in (None, int(T.region[t["ij"]])) for g in DEMAND_RAW[c] for r in g):
                    pot, bias = max(pot, 0.8), bias * CROSS_W
                w.append(pot * bias * (1 + top - count.get(c, 0)) ** 2 * float(np.exp(rng.normal(0, 0.15))))
            c = opts[int(np.argmax(w))]
            if cat == "com" and t["kind"] in ("islands", "islet", "fishing") and "fish" in opts:
                c = "fish"
            count[c] = count.get(c, 0) + 1
            t["needs"][cat] = c
    return count


def reassign_needs(towns, have, economy, supply, balanced=False):
    """Demand mode, after placement: a town need whose producer found no
    site (rough island terrain) goes to the nearest-supplied tier-0 cargo of
    the same category whose producer is placed - the game only gives
    available cargo (isCargoAvailable) - or is dropped. balanced: to the
    least demanded such cargo (the game's imbalance weight), supply only
    breaking ties. Returns the counts."""
    have_n = {}
    for t in towns:
        for c in t["needs"].values():
            have_n[c] = have_n.get(c, 0) + 1
    for t in towns:
        for cat, c in list(t["needs"].items()):
            if TOWN_CARGOS[c][2] in have:
                continue
            opts = [k for k, (lu, tier, src) in sorted(TOWN_CARGOS.items()) if lu == cat and tier == 0
                    and src in have and k in ECON_REQ[economy] and k not in ECONOMY_HIDDEN[economy]]
            new = min(opts, key=lambda k: ((have_n.get(k, 0),) if balanced else ()) + (supply(t, TOWN_CARGOS[k][2]),)
                      ) if opts else None
            log(f"  {t['name']}: need {c} has no {TOWN_CARGOS[c][2]} on the map -> " + (new or "none"))
            have_n[c] -= 1
            if new:
                have_n[new] = have_n.get(new, 0) + 1
                t["needs"][cat] = new
            else:
                del t["needs"][cat]
    count = {}
    for t in towns:
        for c in t["needs"].values():
            count[c] = count.get(c, 0) + 1
    return count


def demand_counts(need_count, economy):
    """Industries for the needed cargos, as the game scales them: per type
    max over the cargos of DEMAND_K x towns x weight, rounded, at least one
    per chain type. Returns (counts, {cargo: [(type, share)]})."""
    req = ECON_REQ[economy]
    w, chains = {}, {}
    for c, n in need_count.items():
        chains[c] = []
        for t, f in req[c].items():
            w[t] = max(w.get(t, 0.0), DEMAND_K * n * f)
            chains[c].append((t, DEMAND_K * n * f))
    counts = {k: 0 for k in INDUSTRIES}
    for t, v in w.items():
        counts[t] = max(1, int(round(v)))
    return counts, chains


def town_needs(towns, placed_tags, rng, economy, supply=None, spawnable=None, cities_tier1=False):
    """The cargo needs a town has at the start, by the game's rules:
    economy.townDevelopment.cargoNeedsPerTown = 2 and the economy's
    townLevels2CargoInfos[0] = one COMMERCIAL + one INDUSTRIAL need
    (placementparamsutil.getDefaultTownLevels2CargoInfos); every town starts
    at level 1-4 (town_cargo_util.ensureState, by residential capacity) and
    further needs come only at levels 5 / 7 (tier 0-1) and 9 / 11 (tier 0-2)
    after cargo has been delivered (town_growth.script.tl). So every town -
    village or city - gets exactly one commercial and one industrial need,
    and only tier-0 cargo (vegetables, fish, meat; planks, fuel, bricks,
    cement), as in the vanilla editor export; with cities_tier1 (all
    industries placed) towns of mean size >= 1.8 may take a tier-1 cargo
    whose producer is on the map. A cargo qualifies when its producer is
    placed or, for spawnable(tag), when the game can spawn the producer (all
    its required inputs are on the map); fish only with fishing grounds (the
    game's isCargoAvailable). Weighted by route to the producer (or to its
    inputs) via supply(town, tag) and balanced across towns, as the game
    weighs by imbalance."""
    count = {}
    hidden = ECONOMY_HIDDEN[economy]
    for t in sorted(towns, key=lambda t: -sum(t["size"])):
        t["needs"] = {}
        city = sum(t["size"]) / 3 >= 1.8
        for cat in ("com", "ind"):
            opts = []
            for c, (k, tier, src) in sorted(TOWN_CARGOS.items()):
                if k != cat or c in hidden or tier > (1 if cities_tier1 and city else 0):
                    continue
                if src in placed_tags or (spawnable is not None and spawnable(src)):
                    opts.append(c)
            if not opts:
                continue
            w = []
            for c in opts:
                p = 1.0 if TOWN_CARGOS[c][1] == 0 else 0.5
                if c == "fish":
                    p *= 1.6 if t["coastal"] else 0.6
                elif c == "vegetables":
                    p *= 0.7 if t["coastal"] else 1.4
                if supply is not None:
                    L = supply(t, TOWN_CARGOS[c][2])
                    p *= 0.05 + float(np.exp(-(max(0.0, L - 3000.0) / 3000.0) ** 2)) if np.isfinite(L) else 0.01
                w.append(p / (1 + count.get(c, 0)))
            w = np.array(w) / sum(w)
            c = opts[int(rng.choice(len(opts), p=w))]
            count[c] = count.get(c, 0) + 1
            t["needs"][cat] = c
    return count


def balance_needs(towns, economy, affinity, avail=None):
    """Start needs as the game gives them: every town exactly one
    commercial and one industrial need (townLevels2CargoInfos level 0:
    1 COMMERCIAL + 1 INDUSTRIAL), tier 0, of cargo the economy knows
    (tropic: fish, meat, vegetables; fuel, planks) and, with avail(cargo),
    whose producer is on the map or can spawn. The game hands each new need
    to the cargo the fewest towns demand (town_growth.script.tl: weight =
    most demanded + 1 - towns demanding it, the biggest wins), so the towns
    per cargo differ by at most one. Which town takes which cargo is ours:
    affinity(town, cargo) > 0 (supply near it) is only the tie-breaker - the
    balanced assignment with the largest summed log affinity
    (linear_sum_assignment; one slot of each cargo above the even share
    carries a large penalty, so exactly the remainder is spread). Returns
    the counts."""
    from scipy.optimize import linear_sum_assignment
    hidden, req = ECONOMY_HIDDEN[economy], ECON_REQ[economy]
    for t in towns:
        t["needs"] = {}
    count = {}
    for cat in ("com", "ind"):
        opts = [c for c, (k, tier, _) in sorted(TOWN_CARGOS.items()) if k == cat and tier == 0 and c in req
                and c not in hidden and (avail is None or avail(c))]
        if not opts or not towns:
            continue
        base, extra = divmod(len(towns), len(opts))
        slots = [(c, 0.0) for c in opts for _ in range(base)] + ([(c, 1e3) for c in opts] if extra else [])
        aff = np.array([[-math.log(max(float(affinity(t, c)), 1e-6)) for c in opts] for t in towns])
        cost = np.array([[aff[n, opts.index(c)] + pen for c, pen in slots] for n in range(len(towns))])
        rows, cols = linear_sum_assignment(cost)
        for r, k in zip(rows, cols):
            c = slots[k][0]
            towns[r]["needs"][cat] = c
            count[c] = count.get(c, 0) + 1
    return count


def demand_affinity(T, home=None):
    """Tie-breaker for balance_needs before the industries are placed: how
    close the terrain allows the chain's raw supply (one of each DEMAND_RAW
    group within ~5 km; the economy's stand-ins only where nothing else
    supplies the group); fish for coastal towns and above all for fishing
    villages and karst-bay towns, vegetables inland; a cargo whose raw input
    has its home region elsewhere x CROSS_W (shipped / round the ridge)."""
    dist = raw_potential(T)
    off = getattr(T, "off", set()) | getattr(T, "stand_in", set())

    def aff(t, c):
        pot = 1.0
        for g in DEMAND_RAW[c]:
            g2 = [r for r in g if r not in off] or list(g)
            pot = min(pot, max(float(np.exp(-(max(0.0, dist[r][t["ij"]] - 1500.0) / 5000.0) ** 2)) for r in g2))
        bias = 1.0
        if c == "fish":
            bias = (3.0 if t["kind"] in ("islands", "islet", "fishing") else 1.6) if t["coastal"] else 0.5
        elif c == "vegetables":
            bias = 0.8 if t["coastal"] else 1.3
        if home and any(home.get(r) not in (None, int(T.region[t["ij"]])) for g in DEMAND_RAW[c] for r in g):
            pot, bias = max(pot, 0.8), bias * CROSS_W
        return 0.05 + pot * bias
    return aff


def supply_affinity(supply):
    """Tie-breaker for balance_needs after placement: route to the producer
    (or to its inputs) via supply(town, tag); fish for coastal towns."""
    def aff(t, c):
        p = 1.0
        if c == "fish":
            p *= 1.6 if t["coastal"] else 0.6
        elif c == "vegetables":
            p *= 0.7 if t["coastal"] else 1.4
        L = supply(t, TOWN_CARGOS[c][2])
        return p * (0.05 + float(np.exp(-(max(0.0, L - 3000.0) / 3000.0) ** 2)) if np.isfinite(L) else 0.01)
    return aff


# --------------------------------------------------------------------------
# industry rules: terrain score (> 0 where the site is allowed) at relax
# level lv (0 = ideal, 3 = loosest). Province, town, input and noise weights
# are applied on top in place_industries; the 4 m CHECK always applies.

def rule_paddy(T, spec, lv):
    """Paddies: flat lowland and valley floors, best by a river."""
    fmin, h_max, rel = ((0.9, 60, 120), (0.85, 100, 200), (0.8, 200, 1e9), (0.75, 1e9, 1e9))[lv]
    f = T.disk("flat3" if lv == 0 else "flat4", 250)
    ok = (T.land & (T.slope < 0.04) & (f >= fmin) & (T.disk("land", 250) >= 0.92) & (T.h < h_max)
          & (T.relief < rel))
    acc_riv = np.exp(-np.maximum(T.d_river - 150, 0) / 1000)
    return np.where(ok, f * np.exp(-T.h / 50) * (0.8 + 0.2 * acc_riv) * T.coastal, -np.inf)


def rule_lowland_field(T, spec, lv):
    """Flat lowland (cotton, clay and sand pits); `wet` draws it to water."""
    fmin, h_max, rel = ((0.85, 80, 150), (0.8, 150, 250), (0.75, 300, 1e9), (0.7, 1e9, 1e9))[lv]
    f = T.disk("flat4", 250)
    ok = (T.land & (T.slope < 0.05) & (f >= fmin) & (T.disk("land", 250) >= 0.92) & (T.h < h_max)
          & (T.relief < rel))
    wet = spec.get("wet", 0.0)
    s = f * np.exp(-T.h / 80) * T.coastal * ((1 - wet) + wet * np.exp(-T.d_water / 600))
    return np.where(ok, s, -np.inf)


def rule_pasture(T, spec, lv):
    """Gentle hills and valley margins (3-12 %), lowish, next to a flat."""
    lo, hi, st, h_max, d_flat = ((0.03, 0.12, 0.1, 120, 600), (0.02, 0.14, 0.15, 200, 1000),
                                 (0.02, 0.15, 0.2, 400, 2000), (0.02, 0.15, 0.25, 1e9, 1e9))[lv]
    ms = T.dry_slope(200)
    ok = (T.land & (ms >= lo) & (ms <= hi) & (T.disk("steep25", 150) < st) & (T.h < h_max)
          & (T.d_bigflat < d_flat) & (T.disk("land", 200) >= 0.85))
    return np.where(ok, gauss(ms, 0.07, 0.035) * np.exp(-T.h / 100) * T.coastal, -np.inf)


def rule_hill_forest(T, spec, lv):
    """Wooded hillside (12-60 % around) with a reasonably flat core, not the
    highest peaks, within 1.5 km of a valley floor so it can be reached."""
    lo, hi, cmax, top, d_flat = ((0.12, 0.6, 0.15, 0.7, 1500), (0.08, 0.65, 0.2, 0.8, 2500),
                                 (0.06, 0.7, 0.24, 0.9, 4000), (0.06, 0.7, 0.24, 1.0, 1e9))[lv]
    ms, core = T.dry_slope(400), T.disk("slope", 80)
    h_top = min(600.0 if lv == 0 else 1e9, top * float(T.h.max()))
    ok = (T.land & (ms >= lo) & (ms <= hi) & (core <= cmax) & (T.h >= 15) & (T.h <= h_top)
          & (T.d_bigflat <= d_flat))
    s = gauss(ms, 0.28, 0.15) * gauss(T.d_bigflat, 600, 700 * (1 + lv)) * np.clip((T.h - 30) / 100, 0.1, 1)
    return np.where(ok, s, -np.inf)


def rule_plantation(T, spec, lv):
    """Rubber on gentle-moderate low hills (5-25 %), flat core, reachable."""
    lo, hi, cmax, h_max, d_flat = ((0.05, 0.25, 0.10, 250, 1000), (0.04, 0.28, 0.12, 400, 2000),
                                   (0.03, 0.3, 0.14, 1e9, 4000), (0.03, 0.3, 0.14, 1e9, 1e9))[lv]
    ms, core = T.dry_slope(300), T.disk("slope", 80)
    ok = (T.land & (ms >= lo) & (ms <= hi) & (core <= cmax) & (T.h >= 10) & (T.h <= h_max)
          & (T.d_bigflat <= d_flat))
    return np.where(ok, gauss(ms, 0.12, 0.07) * np.exp(-T.h / 200), -np.inf)


def rule_hill_pad(T, spec, lv):
    """Mines, quarries, oil wells: a flat pad at the foot of real hills
    (>= 100 m relief within 500 m), not on the peaks, reachable from a
    valley; `inland` prefers the interior and the range (coal, iron)."""
    rel, pmax, top, d_flat = ((100, 0.08, 0.5, 1200), (60, 0.09, 0.7, 2500), (30, 0.095, 0.85, 5000),
                              (0, 0.095, 1.0, 1e9))[lv]
    pad = T.dry_slope(150)
    h_top = min(450.0 if lv == 0 else 1e9, top * float(T.h.max()))
    ok = (T.land & (T.slope < 0.1) & (pad <= pmax) & (T.relief >= rel) & (T.h >= 10) & (T.h <= h_top)
          & (T.d_bigflat <= d_flat) & (T.disk("land", 150) >= 0.92))
    inland = spec.get("inland", 0.0)
    s = (np.clip(T.relief / 300, 0.05, 1) * (1.2 - pad / 0.1) * np.exp(-T.d_bigflat / 1500)
         * ((1 - inland) + inland * np.clip(T.d_sea / 8000, 0.1, 1) * np.where(T.zone == RANGE, 1.5, 1.0)))
    return np.where(ok, s, -np.inf)


def rule_coastal_plant(T, spec, lv):
    """Refinery: flat, low coastal plain with ship access - the coast of a
    sheltered bay or the open coast, the natural harbour or a river mouth.
    Never inland behind hills: within 1 km of the sea up to level 2."""
    fmin, h_max, d_max, rel = ((0.85, 15, 800, 80), (0.8, 30, 1000, 150), (0.75, 60, 1000, 1e9),
                               (0.7, 100, 2500, 1e9))[lv]
    f = T.disk("flat3" if lv == 0 else "flat4", 300)
    d_acc = np.minimum(T.d_sea, T.d_harbour) if lv < 3 else np.minimum(T.d_sea, T.d_mouth)
    ok = (T.land & (T.slope < 0.04) & (f >= fmin) & (T.disk("land", 300) >= 0.87) & (T.h < h_max)
          & (d_acc <= d_max) & (T.relief < rel))
    shelter = 0.5 + 0.5 * np.clip(T.disk("land", 2000) / 0.6, 0, 1)
    s = f * np.exp(-d_acc / 800) * np.exp(-T.h / 40) * shelter
    return np.where(ok, s, -np.inf)


def rule_processing(T, spec, lv):
    """Factories: flat land on a transport corridor (coast, river, open
    valley); `wet` draws it to water (paper mill)."""
    fmin, h_max, rel = ((0.85, 120, 200), (0.8, 250, 350), (0.75, 1e9, 1e9), (0.7, 1e9, 1e9))[lv]
    f = T.disk("flat4", 250)
    ok = (T.land & (T.slope < 0.05) & (f >= fmin) & (T.disk("land", 250) >= 0.92) & (T.h < h_max)
          & (T.relief < rel) & (T.rise < 60))
    corridor = np.maximum(np.maximum(np.exp(-np.maximum(T.d_sea - 300, 0) / 2000),
                                     np.exp(-np.maximum(T.d_river - 150, 0) / 1000)), T.disk("flat4", 2000))
    wet = spec.get("wet", 0.0)
    s = f * (0.4 + 0.6 * corridor) * np.exp(-T.h / 150) * ((1 - wet) + wet * np.exp(-T.d_water / 800))
    return np.where(ok, s, -np.inf)


def water_ok(T, spec, edge):
    return (T.sea & (T.hmax < -0.5) & (T.d_land >= spec["clear"] + DX) & (T.d_edge >= edge)
            & (T.d_harbour >= HARBOUR_GAP))


def rule_offshore(T, spec, lv):
    """Oil platform: the deepest open water (rank of depth; top half first)."""
    rmin, edge = ((0.5, 1200), (0.3, 800), (0.1, 500), (0.0, 300))[lv]
    ok = water_ok(T, spec, edge) & (T.depth_rank >= rmin)
    return np.where(ok, 0.05 + T.depth_rank ** 3, -np.inf)


def rule_fishing(T, spec, lv):
    """Fishing grounds: moderate depth (middle ranks) in the sea and bays."""
    lo, hi, edge = ((0.1, 0.85, 500), (0.0, 0.95, 400), (0.0, 1.0, 300), (0.0, 1.0, 300))[lv]
    ok = water_ok(T, spec, edge) & (T.depth_rank >= lo) & (T.depth_rank <= hi)
    return np.where(ok, (0.1 + gauss(T.depth_rank, 0.45, 0.25)) * (0.3 + T.disk("land", 1500)), -np.inf)


def rule_shallows(T, spec, lv):
    """Sand dredger: shallow-moderate water (low ranks), best off a river mouth."""
    hi, edge = ((0.6, 500), (0.8, 400), (1.0, 300), (1.0, 300))[lv]
    ok = water_ok(T, spec, edge) & (T.depth_rank <= hi)
    return np.where(ok, (0.1 + gauss(T.depth_rank, 0.25, 0.2)) * (0.2 + np.exp(-T.d_mouth / 1500)), -np.inf)


def rule_island_pad(T, spec, lv):
    """Islands theme, an islet's last resort: any pad passing the hill-pad
    footprint (<= 9.5 % over 150 m, dry), at any height (a beach flat)."""
    pad = T.dry_slope(150)
    ok = T.land & (pad <= 0.095) & (T.disk("land", 150) >= 0.92)
    return np.where(ok, 1.2 - pad / 0.1, -np.inf)


def rule_plateau(T, spec, lv):
    """Plateau or block top: a gentle pad (<= 9 % over 150 m), well above
    the lowland, reachable."""
    ms = T.dry_slope(150)
    ok = T.plateau & (ms <= 0.09) & (T.disk("land", 150) >= 0.97)
    s = (1.1 - ms / 0.1) * gauss(T.rise, 150, 150) * (0.5 + T.disk("flat4", 600))
    return np.where(ok, s, -np.inf)


RULES = {k[5:]: v for k, v in globals().items() if k.startswith("rule_")}


def zone_weight(T, rule):
    w = ZONE_W.get(rule)
    if w is None:
        return 1.0
    out = np.zeros(T.h.shape)
    for z, v in w.items():
        out[T.zone == z] = v
    return out


def chain_w(L):
    """Pull of an input at route cost L (m): flat to 3 km (distance makes
    transport demand), half at ~5.5 km, small beyond 9 km and still falling."""
    return 0.03 * np.exp(-np.maximum(L - 9000.0, 0) / 4000.0) + np.exp(-(np.maximum(L - 3000.0, 0) / 3000.0) ** 2)


CHAIN_MAX = (9000.0, 9000.0, 12000.0, np.inf)  # route cost limit to the nearest input per relax level


def reserve_plateaus(T, counts, rng, towns=()):
    """Plateau sites, chosen before the towns (which then keep their
    distance): one industry per top, at most max_sites, hill pads (quarry,
    mines, oil well) before forests. Returns {tag: [(i, j, 0, "plateau")]}."""
    tops = len(np.unique(T.plateau_id[T.plateau]))
    log(f"  plateau tops: {tops}" + (f" ({T.plateau.sum() * DX * DX / 1e6:.1f} km^2)" if tops else
                                     " - plateau industries use their normal rules"))
    out, used, pts = {}, set(), []
    for tag in sorted((k for k in INDUSTRIES if INDUSTRIES[k].get("plateau") and counts[k] > 0),
                      key=lambda k: INDUSTRIES[k]["rule"] != "hill_pad"):
        if len(used) >= min(PLATEAU["max_sites"], tops):
            break
        noise = np.clip(1 + 0.25 * smooth_noise(T.h.shape, rng, 800), 0.4, 1.6)
        score = rule_plateau(T, INDUSTRIES[tag], 0) * noise
        score[~T.main | (T.d_water < 60) | (T.d_edge < EDGE_GAP) | np.isin(T.plateau_id, list(used))] = -np.inf
        for t in towns:                      # (demand mode: towns are placed first)
            block(score, *t["ij"], town_gap(t, tag))
        if pts:                              # spread over the plateau groups
            score = np.where(np.isfinite(score), score * (0.15 + 0.85 * (1 - np.exp(-dist_to(pts, T.h.shape) / 3000))),
                             -np.inf)
        for p in pts:
            block(score, *p, IND_GAP)
        new, _ = pick(score, 1, 0.0, lambda i, j: not site_check(T, *T.xy(i, j), tag, "plateau")[1])
        for i, j in new:
            out[tag] = [(i, j, 0, "plateau")]
            used.add(int(T.plateau_id[i, j]))
            pts.append((i, j))
            log(f"  {tag}: plateau site {T.rise[i, j]:.0f} m above the lowland (h {T.h[i, j]:.0f} m)")
    if tops and not used:
        log("  plateau tops too small or too rough for an industry footprint - normal rules")
    return out


def town_gap(t, tag):
    """Distance an industry keeps from a town (m): the town's built-up area
    grows with its size; fields need room too."""
    return (TOWN_GAP + 300 * max(0.0, sum(t["size"]) / 3 - 0.7)
            + (200.0 if INDUSTRIES[tag]["rule"] in FIELD_RULES and not INDUSTRIES[tag]["water"] else 0.0))


def seg_dist(p, a, b):
    """Distance (cells) from p to the segment a-b."""
    ax, ay, bx, by, px, py = a[0], a[1], b[0], b[1], p[0], p[1]
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / max(1e-9, dx * dx + dy * dy)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


class Placer:
    """Industry placement against the towns: route fields, gaps, corridors."""

    def __init__(self, T, R, towns, rng, counts=None, future=False):
        self.T, self.R, self.rng, self.counts = T, R, rng, counts or {}
        self.future = future                 # processors are left to the game: plan for them anyway
        self._links, self._rules, self._town_fields = {}, {}, {}
        self.placed = {k: [] for k in INDUSTRIES}     # tag -> [(i, j, level, site)]
        self.corr = []                                 # (industry cell, town cell)
        self.unplaced = []
        self.home = {}                                 # tag -> home region id (interaction regions)
        self.ship_land = None                          # extra land for ship-served (island) sites
        self.rule_override = {}                        # tag -> terrain rule name instead of its own
        self.stand_in_ok = False                       # the economy's stand-ins only where the primary failed
        self.set_towns(towns)

    def set_towns(self, towns):
        T, R = self.T, self.R
        self.towns = towns
        nc = T.nc
        key = tuple(sorted(t["ij"] for t in towns))
        if key not in self._town_fields:
            self._town_fields[key] = R.run(R.init_at([t["ij"] for t in towns]), mode="road")
        cost, L, _, src = self._town_fields[key]
        src = src.reshape(nc, nc)
        si, sj = np.divmod(np.maximum(src, 0), nc)
        ii, jj = np.indices((nc, nc))
        self.town_len = L
        self.town_src = np.where(src >= 0, src, -1)
        straight = np.hypot(ii - si, jj - sj) * DX
        self.approach = np.isfinite(L) & (L <= APPROACH[0] * straight + APPROACH[1])
        big = np.zeros(T.h.shape)
        for t in towns:
            sl, d2 = window(T.h.shape, *t["ij"], int(3600 / DX))
            big[sl] = np.maximum(big[sl], sum(t["size"]) / 9 * gauss(np.sqrt(d2), 1200, 1000))
        self.big = big

    def town_factor(self, mode):
        L = np.where(np.isfinite(self.town_len), self.town_len, 1e9)
        if mode == "near":
            return 0.3 + gauss(L, 1800, 1500)
        if mode == "far":
            return np.clip((L - 1000) / 3000, 0.15, 1)
        if mode == "big":
            return 0.2 + self.big
        return 1.0

    def gap(self, tag):
        return FIELD_GAP if INDUSTRIES[tag]["rule"] in FIELD_RULES else IND_GAP

    def excluded(self, score, tag, own_spacing, lv=0, site=""):
        """Hard limits: mainland, shore and edge gaps, towns, other industries."""
        T, spec = self.T, INDUSTRIES[tag]
        if site == "island":
            isl = T.islands if self.ship_land is None else T.islands | self.ship_land
            score[~isl | (T.d_water < 60) | (T.d_edge < EDGE_GAP)] = -np.inf
        elif not spec["water"]:
            score[~T.main | (T.d_water < 60) | (T.d_edge < EDGE_GAP)] = -np.inf
        score[T.d_edge < 400] = -np.inf
        gap_t = FAR_GAP if spec["town"] == "far" and lv < 2 else 0.0
        for t in self.towns:                 # bigger towns grow further
            block(score, *t["ij"], max(gap_t, town_gap(t, tag)))
        for k, pts in self.placed.items():
            if site == "island" and T.theme == "islands" and INDUSTRIES[k]["water"]:
                continue                     # (an islet's site and the fishing grounds off it share no road)
            for p in pts:
                g = min(self.gap(tag), self.gap(k))          # FIELD_GAP between two field industries
                block(score, *p[:2], max(own_spacing, g) if k == tag else g)
        return score

    def corridor_ok(self, c, tag):
        """Its road to the town is clear of other industries, and it does
        not sit on another industry's road."""
        if INDUSTRIES[tag]["water"]:
            return True
        T = self.T
        s = int(self.town_src[c])
        if s < 0:
            return False
        tc = divmod(s, T.nc)
        lim = CORRIDOR / DX
        for k, pts in self.placed.items():
            if INDUSTRIES[k]["water"]:
                continue
            for p in pts:
                if seg_dist(p[:2], c, tc) < lim:
                    return False
        for a, b in self.corr:
            if seg_dist(c, a, b) < lim and cdist(c, a) > 0:
                return False
        return True

    def accept(self, tag, site=""):
        T = self.T

        def f(i, j):
            if site_check(T, *T.xy(i, j), tag, site)[1]:
                return False
            if site == "island" and self.R.ship:         # a road (grade <= 10 %) down to its landing
                return bool(self.landing()[i, j] <= 3000)
            if INDUSTRIES[tag]["water"] or site == "island":
                return True
            return bool(self.approach[i, j]) and self.corridor_ok((i, j), tag)
        return f

    def landing(self):
        """Road length (m) from the shore of the island land (ship-served sites)."""
        if getattr(self, "_landing", None) is None:
            isl = self.T.islands if self.ship_land is None else self.T.islands | self.ship_land
            self._landing = self.R.run(np.where(self.R.shore & isl, 0.0, np.inf), mode="road")[1]
        return self._landing

    def add(self, tag, pts, lv, site=""):
        for i, j in pts:
            self.placed[tag].append((i, j, lv, site))
            if not INDUSTRIES[tag]["water"] and site != "island" and self.town_src[i, j] >= 0:
                self.corr.append(((i, j), divmod(int(self.town_src[i, j]), self.T.nc)))

    def members(self, group):
        land = [p[:2] for t in group for p in self.placed[t] if not INDUSTRIES[t]["water"]]
        water = [p[:2] for t in group for p in self.placed[t] if INDUSTRIES[t]["water"]]
        return land, water

    def link_weight(self, group, lv):
        """Route pull towards a group of inputs; sites where the route is
        > CHAIN_FLAG x straight (across the range or a bay), or by ship
        from a land input on another landmass, are damped (excluded at
        level 0-1)."""
        T = self.T
        land, water = self.members(group)
        if not land and not water:
            return 1.0
        key = (tuple(sorted(land)), tuple(sorted(water)))
        if key not in self._links:
            cost, L, member = self.R.chain_field(land, water)
            mi, mj = np.divmod(np.maximum(member, 0), T.nc)
            ii, jj = np.indices(T.h.shape)
            straight = np.maximum(np.hypot(ii - mi, jj - mj) * DX, 1.0)
            far = (member < 0) | (L > CHAIN_FLAG * straight)
            if self.R.ship:                  # across the sea from a land input: like across the range
                U = units(T)                 # (unless the input is an island site: only ships reach it)
                lab_m = U[mi, mj]
                far |= (member >= 0) & (lab_m > 0) & (lab_m != U) & T.main[mi, mj]
            fin = np.isfinite(cost)
            self._links[key] = (np.where(fin, chain_w(np.where(fin, cost, 0.0)), -1.0).astype(np.float32), far, cost)
        w0, far, cost = self._links[key]
        w = np.where(w0 >= 0, w0, 0.0 if lv < 3 else 0.01)
        if lv < 3:
            w = np.where(cost > CHAIN_MAX[lv], 0.0, w)
        return w * np.where(far, (0.0, 0.0, 0.3, 1.0)[lv], 1.0)

    def place(self, tag, n, lv_from=0, near=None, quiet=False, site="", lv_to=LEVELS - 1):
        """Place n of tag (greedy per relax level). near = weight array
        (> 0 where allowed) for targeted placement (regions, dead zones).
        Types the map's economy lacks (or does not use) are never placed,
        its stand-ins (oil well, sand pit) only via place_industries' fallback."""
        T, spec = self.T, INDUSTRIES[tag]
        if tag in getattr(T, "off", ()) or (tag in getattr(T, "stand_in", ()) and not self.stand_in_ok):
            return 0
        linked = [t for g in spec["needs"] for t in g] + list(spec["near"])
        base = self.town_factor(spec["town"]) * np.clip(1 + 0.25 * smooth_noise(T.h.shape, self.rng, 800), 0.4, 1.6)
        others = [p[:2] for k, v in self.placed.items() if k not in linked for p in v]
        if others:                           # spread over the map, away from unrelated industries
            base = base * (1 - 0.5 * np.exp(-dist_to(others, T.h.shape) / 2500))
        if near is not None:
            base = base * near
        if self.home.get(tag):               # island specialisation: its home region first
            base = base * np.where(T.region == self.home[tag], 1.0, HOME_OFF)
        if getattr(self, "cover_pull", False) and spec["rule"] in HILL_RULES:   # resources out into the gaps
            d = dist_to([t["ij"] for t in self.towns] + [p[:2] for v in self.placed.values() for p in v], T.h.shape)
            base = base * (0.3 + 0.7 * np.clip(d / 4000.0, 0, 1))
        co = []                              # the other inputs of the processors this one feeds
        for k, sp in INDUSTRIES.items():
            if ((self.counts.get(k, 0) > 0 or self.future and k not in getattr(T, "off", ()))
                    and any(tag in g for g in sp["needs"])):
                co += [g for g in sp["needs"] if tag not in g and g not in co]
        zw = zone_weight(T, spec["rule"]) if site != "island" else 1.0
        diag, got = [], 0
        acc = self.accept(tag, site)
        for lv in range(lv_from, lv_to + 1):
            if got >= n:
                break
            if lv < 3:
                weight = base * zw
            elif spec["rule"] in ("processing", "coastal_plant"):   # never on mesa tops or in the range
                weight = base * np.where((T.zone == MESA) | (T.zone == RANGE), 0.0, np.maximum(zw, 0.05))
            else:
                weight = base * np.maximum(zw, 0.05)
            for g in list(spec["needs"]) + [(t,) for t in spec["near"]]:
                weight = weight * self.link_weight(g, lv)
            for g in co:
                if any(self.placed[t] for t in g):
                    weight = weight * (0.25 + 0.75 * self.link_weight(g, 3))
            f = (1.0, 0.8, 0.65, 0.5)[lv]
            rname = self.rule_override.get(tag, spec["rule"])
            if (tag, lv, rname) not in self._rules:
                self._rules[(tag, lv, rname)] = RULES[rname](T, spec, lv)
            terrain = self._rules[(tag, lv, rname)]
            score = np.full(terrain.shape, -np.inf)
            m = np.isfinite(terrain) & (weight > 0)
            score[m] = terrain[m] * weight[m]
            score = self.excluded(score, tag, spec["spacing"] * f, lv, site)
            new, fails = pick(score, n - got, spec["spacing"] * f, acc, tries=250)
            self.add(tag, new, lv, site)
            got += len(new)
            diag.append((lv, np.isfinite(terrain).sum() * DX * DX / 1e4, np.isfinite(score).sum() * DX * DX / 1e4,
                         fails))
            if new and lv and not quiet:
                log(f"  {tag}: {len(new)} placed at relax level {lv}")
        if got < n and not quiet:
            lv, a_t, a_s, fails = diag[-1]
            why = (f"no site even at relax level {LEVELS - 1}: {a_t:.0f} ha fit the '{spec['rule']}' terrain rule, "
                   f"{a_s:.0f} ha left after the gaps to towns and industries"
                   + (", edge and harbour" if spec["water"] else ", mainland and edge")
                   + f", {fails} candidate cells failed the 4 m, road-approach or corridor check")
            self.unplaced.append((tag, n - got, why))
            log(f"  {tag}: {n - got}/{n} not placed yet: {why}")
        return got


def place_industries(T, R, towns, counts, rng, reserved=None, future=False, fixed=False, home=None):
    """Returns the Placer with the industries placed. future: processors are
    left to the game's spawning; raw inputs of the same processor are still
    drawn together (iron ore and coal for a steel mill, ...). home: the raw
    types' home regions (specialise); in a region without towns they go on
    as island sites (ship)."""
    P = Placer(T, R, towns, rng, counts, future)
    P.home = dict(home or {})
    P.fill_extra = 4 if future else 0
    P.cover_pull = fixed                     # demand mode: chain resources spread into the unserved land
    for tag, pts in (reserved or {}).items():
        for i, j, lv, site in pts:           # plateau tops need a road down
            if P.approach[i, j]:
                P.add(tag, [(i, j)], lv, site)
            else:
                log(f"  {tag}: plateau site dropped - no road (grade <= 10 %) to a town")
    if counts["fishing_grounds"] > 0:        # fishing grounds among / off each karst archipelago
        counts["fishing_grounds"] = max(counts["fishing_grounds"], len(T.archipelagos) + (0 if fixed else 1))
        for arch in T.archipelagos:
            d = edt(arch["mask"])
            if P.place("fishing_grounds", 1, near=np.where(d <= 2500, np.exp(-(d / 1500) ** 2), 0.0), quiet=True):
                log(f"  karst islands ({arch['n']}): fishing grounds at {T.xy(*P.placed['fishing_grounds'][-1][:2])}")

    def scarcity(k):
        if counts[k] <= 0:
            return 0.0
        s = RULES[INDUSTRIES[k]["rule"]](T, INDUSTRIES[k], 0)
        ok = np.isfinite(s) & (T.main | T.wet) & (T.d_edge >= EDGE_GAP)
        return ok.sum() / counts[k]
    area = {k: scarcity(k) for k in INDUSTRIES}
    order, done = [], set()
    while len(order) < len(INDUSTRIES):
        ready = [k for k in INDUSTRIES if k not in done      # every wanted input type placed first
                 and all(t in done for g in INDUSTRIES[k]["needs"] for t in g if counts[t] > 0)]
        if not ready:
            order += [k for k in INDUSTRIES if k not in done]
            break
        k = min(ready, key=lambda k: area[k])
        order.append(k)
        done.add(k)
    for tag in order:
        spec, n = INDUSTRIES[tag], counts[tag]
        if n <= 0 or len(P.placed[tag]) >= n:
            continue
        missing = [g for g in spec["needs"] if not any(P.placed[t] for t in g)]
        if missing:
            why = " and ".join("/".join(g) for g in missing)
            P.unplaced.append((tag, n, f"needs {why}, which is not on the map"))
            log(f"  NOT PLACED {tag} x{n}: needs {why}, which is not on the map")
            continue
        r = T.reg[P.home[tag] - 1] if P.home.get(tag) else None
        if r is not None and not any(int(T.region[t["ij"]]) == r["id"] for t in towns):
            if P.place(tag, 1, near=r["mask"].astype(float), quiet=True, site="island"):    # town-less home: by ship
                log(f"  {tag}: island site in its home region, {r['name']}, at {T.xy(*P.placed[tag][-1][:2])}")
        P.place(tag, n - len(P.placed[tag]))
        fb, short = getattr(T, "fallback", {}).get(tag), n - len(P.placed[tag])
        if fb and short > 0:                 # the game's stand-in where the primary finds no site
            P.stand_in_ok = True
            got = P.place(fb, short, quiet=True)
            P.stand_in_ok = False
            if got:
                counts[tag] -= got
                counts[fb] = counts.get(fb, 0) + got
                log(f"  {tag}: {got} replaced by {fb} (the economy's placement fallback: no {tag} site)")
    return P


def far_inputs(P, tag, ij):
    """Largest chain-route cost (m) from the site to its nearest input of each group."""
    worst = 0.0
    for g in INDUSTRIES[tag]["needs"]:
        land, water = P.members(g)
        if land or water:
            worst = max(worst, float(P.R.chain_field(land, water)[0][ij]))
    return worst


def make_room(T, picker, P, towns, counts):
    """Industries that found no land (gaps to the towns): drop a gap-fill
    town near the best land for them, if the street MST still passes
    without it, and place them. Processors left with an input more than
    CHAIN_MAX[1] away (route cost) are re-placed now that every industry is
    on the map, when that brings them >= 500 m nearer; a small town is
    dropped for that only when the input is >= 10 km away and the move
    saves >= 3 km."""
    def undo(tag, n0):
        while len(P.placed[tag]) > n0:
            c = P.placed[tag].pop()[:2]
            P.corr = [x for x in P.corr if x[0] != c]

    def drop_and_place(tag, need, good):
        nonlocal towns
        spec = INDUSTRIES[tag]
        land = np.isfinite(RULES[spec["rule"]](T, spec, 3)) & (np.asarray(zone_weight(T, spec["rule"])) > 0)
        fills = [s for s in picker.chosen if s.get("gapfill")           # (never a landmass's only town)
                 and sum(T.mass_lab[t["ij"]] == T.mass_lab[s["ij"]] for t in picker.chosen) > 1]
        fills.sort(key=lambda s: -float(land[window(T.h.shape, *s["ij"], int(1300 / DX))[0]].mean()))
        for s in fills[:2]:
            rest = [c for c in picker.chosen if c is not s]
            if picker.evaluate(rest)[0][0]:
                continue
            towns_wo = [t for t in towns if t["ij"] != s["ij"]]
            P.set_towns(towns_wo)
            n0 = len(P.placed[tag])
            if P.place(tag, need, quiet=True) >= need and good():
                gone = next(t for t in towns if t["ij"] == s["ij"])
                picker.chosen, towns = rest, towns_wo
                return gone
            undo(tag, n0)
            P.set_towns(towns)
        return None

    for tag in INDUSTRIES:
        if counts[tag] <= 0 or any(not any(P.placed[t] for t in g) for g in INDUSTRIES[tag]["needs"]):
            continue
        need = counts[tag] - len(P.placed[tag])
        if need > 0:
            if P.place(tag, need, quiet=True) < need:
                gone = drop_and_place(tag, need, lambda: True)
                if gone:
                    log(f"  {tag}: small town {gone['name']} dropped to make room")
            continue
        for k, (i, j, lv, site) in enumerate(list(P.placed[tag])):
            if not INDUSTRIES[tag]["needs"] or far_inputs(P, tag, (i, j)) <= CHAIN_MAX[1]:
                continue
            before = far_inputs(P, tag, (i, j))
            old = P.placed[tag].pop(k)
            corr = [c for c in P.corr if c[0] == (i, j)]
            P.corr = [c for c in P.corr if c[0] != (i, j)]
            n0 = len(P.placed[tag])
            after = lambda: far_inputs(P, tag, P.placed[tag][-1][:2])
            how = ""
            if P.place(tag, 1, quiet=True) and after() < before - 500:
                how = "moved"
            else:
                undo(tag, n0)
                if before >= 10000:
                    gone = drop_and_place(tag, 1, lambda: after() < before - 3000)
                    how = f"moved, small town {gone['name']} dropped" if gone else ""
            if how:
                log(f"  {tag}: {how} - nearer its inputs (route cost {before / 1000:.1f} -> {after() / 1000:.1f} km)")
            else:
                P.placed[tag].insert(k, old)
                P.corr += corr
            break
    pull_inputs(T, P)
    if getattr(P, "cover_pull", False):
        pull_raw(T, P)
    P.unplaced = [(t, n, why) for t, n, why in P.unplaced if len(P.placed[t]) < counts[t]]
    return towns


def pull_raw(T, P):
    """Demand mode: every land raw input of a processor (not only the
    nearest of its group, e.g. an oil well beside the platforms) within
    CHAIN_MAX[1] route cost of a processor it feeds; a farther one is moved
    towards it when that saves >= 2 km."""
    for tag in INDUSTRIES:
        for i, j, _, _ in list(P.placed[tag]):
            cost = None
            for g in INDUSTRIES[tag]["needs"]:
                for mtag in g:
                    if INDUSTRIES[mtag]["water"] or INDUSTRIES[mtag]["needs"] and mtag != "livestock_farm":
                        continue
                    for k, (mi, mj, lv, site) in enumerate(list(P.placed[mtag])):
                        if cost is None:
                            cost = P.R.chain_field([(i, j)])[0]
                        c0 = float(cost[mi, mj])
                        if c0 <= CHAIN_MAX[1]:
                            continue
                        if P.home.get(mtag) and P.home[mtag] == int(T.region[mi, mj]) and np.isfinite(c0):
                            continue         # in its home region (specialisation): it ships
                        old = P.placed[mtag].pop(k)
                        corr = [c for c in P.corr if c[0] == (mi, mj)]
                        P.corr = [c for c in P.corr if c[0] != (mi, mj)]
                        d = dist_to([(i, j)], T.h.shape)
                        ok = False
                        if P.place(mtag, 1, near=np.exp(-(d / 4000.0) ** 2), quiet=True):
                            new = P.placed[mtag][-1][:2]
                            c1 = float(cost[new])
                            ok = c1 <= c0 - 2000
                            if ok:
                                log(f"  {mtag}: moved towards the {tag} it feeds (route cost {c0 / 1000:.1f} -> "
                                    f"{c1 / 1000:.1f} km)")
                            else:
                                P.placed[mtag].pop()
                                P.corr = [c for c in P.corr if c[0] != new]
                        if not ok:
                            P.placed[mtag].insert(k, old)
                            P.corr += corr


def pull_inputs(T, P):
    """A processor whose nearest input of a group is itself a processor
    more than CHAIN_MAX[1] away (route cost): move that input processor
    towards it, if the link gets >= 2 km shorter and the moved one's own
    inputs stay within CHAIN_MAX[1] (or no farther than before)."""
    for tag in INDUSTRIES:
        for i, j, _, _ in list(P.placed[tag]):
            for g in INDUSTRIES[tag]["needs"]:
                land, water = P.members(g)
                if not land:
                    continue
                cost, _, member = P.R.chain_field(land, water)
                if cost[i, j] <= CHAIN_MAX[1] or member[i, j] < 0:
                    continue
                m = divmod(int(member[i, j]), T.nc)
                mtag = next((t for t in g for p in P.placed[t] if p[:2] == m), None)
                if mtag is None or not INDUSTRIES[mtag]["needs"]:
                    continue                  # raw inputs stay where the resource is
                k = next(n for n, p in enumerate(P.placed[mtag]) if p[:2] == m)
                link0, own0 = float(cost[i, j]), far_inputs(P, mtag, m)
                old = P.placed[mtag].pop(k)
                corr = [c for c in P.corr if c[0] == m]
                P.corr = [c for c in P.corr if c[0] != m]
                d = dist_to([(i, j)], T.h.shape)
                ok = False
                if P.place(mtag, 1, near=np.exp(-(d / 4000.0) ** 2), quiet=True):
                    new = P.placed[mtag][-1][:2]
                    land2, water2 = P.members(g)
                    link1 = float(P.R.chain_field(land2, water2)[0][i, j])
                    own1 = far_inputs(P, mtag, new)
                    ok = link1 <= link0 - 2000 and own1 <= max(CHAIN_MAX[1], own0)
                    if ok:
                        log(f"  {mtag}: moved towards the {tag} it supplies (route cost {link0 / 1000:.1f} -> "
                            f"{link1 / 1000:.1f} km; its own inputs {own1 / 1000:.1f} km)")
                    else:
                        P.placed[mtag].pop()
                        P.corr = [c for c in P.corr if c[0] != new]
                if not ok:
                    P.placed[mtag].insert(k, old)
                    P.corr += corr


def name_industries(T, towns, industries):
    """Suggested names the way the game forms them, "<town> <display name>",
    after the nearest town by road (water industries: straight line); a name
    already taken goes to the next nearest town."""
    if not towns:
        return
    used = set()
    for it in industries:
        src = it.get("town_src", -1)
        ref = divmod(int(src), T.nc) if src is not None and src >= 0 else it["ij"]
        order = sorted(towns, key=lambda t: (t["ij"] != ref, cdist(t["ij"], ref), cdist(t["ij"], it["ij"])))
        kind = INDUSTRIES[it["tag"]]["name"]
        name = next((f"{t['name']} {kind}" for t in order if f"{t['name']} {kind}" not in used),
                    f"{order[0]['name']} {kind}")
        used.add(name)
        it["name"] = name


def industry_list(T, P, rng):
    out = []
    for tag in INDUSTRIES:
        spec = INDUSTRIES[tag]
        for i, j, lv, site in P.placed[tag]:
            if spec["water"]:
                a = float(rng.uniform(-math.pi / 2, math.pi / 2))
            elif spec["rule"] == "coastal_plant":
                a = contour_angle(T.cx[i, j], T.cy[i, j], rng, 1e-4)   # along the coast
            else:
                a = contour_angle(T.gx[i, j], T.gy[i, j], rng)
            x, y = T.xy(i, j)
            src = int(P.town_src[i, j]) if not spec["water"] else -1
            out.append(dict(tag=tag, ij=(i, j), x=x, y=y, angle=a, level=lv, site=site, town_src=src))
    name_industries(T, P.towns, out)
    return out


def contour_angle(gx, gy, rng, eps=0.004):
    """Angle in (-pi/2, pi/2] of the contour through a point (long side
    along the contour), random where the ground is level."""
    if math.hypot(gx, gy) < eps:
        return float(rng.uniform(-math.pi / 2, math.pi / 2))
    a = math.atan2(gy, gx) + math.pi / 2
    return (a + math.pi / 2) % math.pi - math.pi / 2


# --------------------------------------------------------------------------
# coverage: is there a reason to go to every part of the map?

def coverage(T, towns, industries):
    """Share of mainland land within COVER_R of a town or land industry,
    the largest gap (m) and its cell, per-province shares, and the
    distance field."""
    pts = [t["ij"] for t in towns] + [it["ij"] for it in industries if not INDUSTRIES[it["tag"]]["water"]]
    d = dist_to(pts, T.h.shape)
    land = T.main & ~T.islands
    share = float((d[land] <= COVER_R).mean())
    k = int(np.argmax(np.where(land, d, -1)))
    per = {ZONE_NAMES[z]: float((d[land & (T.zone == z)] <= COVER_R).mean())
           for z in ZONE_NAMES if (land & (T.zone == z)).sum() > 200}
    return dict(share=share, gap=float(d.flat[k]), gap_ij=divmod(k, T.nc), per=per, d=d)


def fmt_cov(c):
    per = ", ".join(f"{k} {v * 100:.0f}%" for k, v in c["per"].items())
    return (f"{c['share'] * 100:.1f}% of mainland land within {COVER_R / 1000:.1f} km of a town or industry, "
            f"largest gap {c['gap'] / 1000:.1f} km; by province: {per}")


def resource_cells(industries):
    return [it["ij"] for it in industries if INDUSTRIES[it["tag"]]["rule"] in HILL_RULES or it["site"] == "plateau"]


def region_cover(T, towns, industries):
    """Per hill/range/mesa region: resource industries in it (or within
    400 m of it), the number it should have (1 + 1 per 15 km^2, max 4) and
    its share of ground within COVER_R of a town or land industry."""
    d = coverage(T, towns, industries)["d"]
    res = resource_cells(industries)
    out = []
    for r in T.regions:
        if "near" not in r:
            r["near"] = edt(r["mask"]) <= 400
        n = sum(bool(r["near"][c]) for c in res)
        out.append(dict(r=r, n=n, need=min(4, 1 + int(r["area"] / 15)), share=float((d[r["mask"]] <= COVER_R).mean())))
    return out


def fmt_regions(rc):
    return "; ".join(f"{ZONE_NAMES[x['r']['zone']]} {x['r']['area']:.0f} km^2: {x['n']} resource"
                     f"{'s' if x['n'] != 1 else ''}, {x['share'] * 100:.0f}% served" for x in rc)


def islet_served(T, isl, industries):
    """An islet has a reason to go: an industry on it, or water industries
    within 1.5 km of it."""
    d = None
    for it in industries:
        if isl["mask"][it["ij"]]:
            return True
        if INDUSTRIES[it["tag"]]["water"]:
            d = edt(isl["mask"]) if d is None else d
            if d[it["ij"]] <= 1500:
                return True
    return False


def islet_sites(T, P, usable, added):
    """Islands theme: every island (land component, >= ISLET_SITE_KM2,
    largest first) with neither a town nor a land industry on it gets
    island industries reached by ship, 1 + 1 per 10 km^2, up to ISLET_MAX
    in all - a steep volcano too rough for a town, an islet a short way off
    a bigger island (its land becomes island land: no road reaches it):
    a resource with a consumer on the map (forest, quarry, plantation,
    mines, farms, clay; the types least used so far first), else a quarry
    or forest; where no land site fits, fishing grounds off it (when fish
    is wanted). T.islets lists these islands. Other themes: T.islets as
    keep_masses left it (landmasses that got no town)."""
    if T.theme == "islands":
        lab, nl = ndimage.label(~T.wet, structure=np.ones((3, 3)))
        area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        area[0] = 0
        towns_ij = [t["ij"] for t in P.towns]
        T.islets = []
        for k in np.argsort(-area, kind="stable"):
            if area[k] < ISLET_SITE_KM2:
                break
            m = lab == k
            if not any(m[c] for c in towns_ij):
                ii, jj = np.nonzero(m)
                T.islets.append(dict(mask=m, km2=float(area[k]), centre=(int(ii.mean()), int(jj.mean()))))
    n, used = 0, {}
    for isl in list(T.islets):
        m = isl["mask"]
        if any(m[p[:2]] for t, v in P.placed.items() if not INDUSTRIES[t]["water"] for p in v):
            continue
        if not T.islands[m].all():           # an islet bridged to a town's landmass: ship-served too
            T.islands |= m
            P._landing = None
        d = edt(m)
        on = 0
        for _ in range(1 + int(isl["km2"] // 10)):
            if n >= ISLET_MAX:
                return
            land = sorted(usable(ISLET_TYPES + ("farm", "livestock_farm", "clay_pit")), key=lambda t: used.get(t, 0))
            off = getattr(T, "off", set()) | getattr(T, "stand_in", set())
            land += [t for t in ("quarry", "forest", "farm") if t not in land and t not in off]   # (stable order)
            fish = ["fishing_grounds"] if P.placed["fishing_grounds"] and not on else []
            if off and P.placed["oil_platform"] and not on:      # (an economy without the quarry: water work off it)
                fish.append("oil_platform")
            pad = [] if "quarry" in off else [("quarry", "island_pad")]
            got = None
            for t, rule in [(t, None) for t in land] + pad + [(t, None) for t in fish]:
                water = INDUSTRIES[t]["water"]
                if water and islet_served(T, isl, [dict(tag=q, ij=p[:2]) for q, v in P.placed.items() for p in v]):
                    break
                near = np.where(d <= 2000, np.exp(-(d / 1000) ** 2), 0.0) if water else m.astype(float)
                P.rule_override = {t: rule} if rule else {}      # (a quarry on any dry pad, as a last resort)
                done = P.place(t, 1, near=near, quiet=True, site="" if water else "island")
                P.rule_override = {}
                if done:
                    got = t
                    break
            if got is None:
                break
            c = P.placed[got][-1][:2]
            added.append((got, c, "islet"))
            water = INDUSTRIES[got]["water"]
            log(f"  {'island' if isl['km2'] >= MASS_KM2 else 'islet'} {isl['km2']:.1f} km^2 without a town: +{got} "
                f"{'off it' if water else 'on it'} at {T.xy(*c)}")
            n += 1
            on += not water
            used[got] = used.get(got, 0) + 1
            if water:
                break


def fill_coverage(T, P, towns):
    """Reasons to go everywhere: (1) a quarry on an island of each karst
    archipelago if one is big and flat enough; (2) resource industries in
    every hill, range and mesa region (1 + 1 per 15 km^2), on its best flat
    pockets; (3) resource industries in the remaining dead zones (land >
    GAP_GOAL from any town or industry), each chosen to suit the province and
    with a consumer on the map (or, when processors are left to the game, one
    that some processor takes); (4) more in regions still < 80 % served."""
    added = []
    off = getattr(T, "off", set()) | getattr(T, "stand_in", set())   # (the economy's: none, or stand-ins only)
    consumers = {t for k, v in P.placed.items() if v or P.future and k not in off
                 for g in INDUSTRIES[k]["needs"] for t in g}
    town_goods = {"farm", "livestock_farm"}
    allowed = getattr(P, "fill_types", None)       # demand mode: only the needed chains' raw types
    usable = lambda ts: sorted((t for t in ts if (t in consumers or t in town_goods) and t not in off
                                and (allowed is None or t in allowed)), key=lambda t: len(P.placed[t]))
    inds = lambda: industry_list(T, P, np.random.default_rng(0))
    for arch in T.archipelagos:
        if P.place("quarry", 1, near=arch["mask"].astype(float), quiet=True, site="island"):
            c = P.placed["quarry"][-1][:2]
            added.append(("quarry", c, "karst islands"))
            log(f"  karst islands ({arch['n']}): +quarry on an island at {T.xy(*c)}")
    islet_sites(T, P, usable, added)
    budget = MAX_FILL + len(T.archipelagos) + (P.fill_extra if hasattr(P, "fill_extra") else 0)
    if getattr(P, "fill_cap", None) is not None:
        budget = P.fill_cap
    dead_only = T.theme == "islands" and budget == 0      # islands, demand mode: the empty hill areas still
    if dead_only:                                         # get a raw input of a chain on the map (step 3)
        budget = len(added) + DEMAND_FILL_ISL

    def region_pass(pred, cap):
        """Add hill resources to regions matching pred(x), worst first."""
        while len(added) < budget:
            rc = [x for x in region_cover(T, towns, inds()) if pred(x) and not x["r"].get("done")
                  and x["r"].get("added", 0) < cap]
            if not rc:
                return
            x = min(rc, key=lambda x: (x["n"] - x["need"], x["share"]))
            r = x["r"]
            d = coverage(T, towns, inds())["d"]
            g = np.unravel_index(int(np.argmax(np.where(r["mask"], d, -1))), d.shape)
            dg = dist_to([g], T.h.shape)
            near = np.where(edt(r["mask"]) <= 300, np.exp(-(dg / 2500) ** 2), 0.0)
            ok = False
            for t in usable(FILL.get(r["zone"], FILL[HILLS])):
                if INDUSTRIES[t]["rule"] not in HILL_RULES:
                    continue
                if P.place(t, 1, near=near, quiet=True):
                    c = P.placed[t][-1][:2]
                    added.append((t, c, ZONE_NAMES[r["zone"]]))
                    log(f"  {ZONE_NAMES[r['zone']]} region {r['area']:.0f} km^2 ({x['n']}/{x['need']} resources, "
                        f"{x['share'] * 100:.0f}% served): +{t} at {T.xy(*c)}")
                    ok = True
                    break
            r["added"] = r.get("added", 0) + ok
            if not ok:
                r["done"] = True

    # (2) every hill, range and mesa region gets its resources
    if not dead_only:
        region_pass(lambda x: x["n"] < x["need"], 4)
    # (3) remaining dead zones
    tried = np.zeros(T.h.shape, bool)
    for _ in range(2 * MAX_FILL):
        if len(added) >= budget:
            break
        d = np.where(T.main & ~T.islands & ~tried, coverage(T, towns, inds())["d"], -1)
        k = int(np.argmax(d))
        if d.flat[k] <= GAP_GOAL:
            break
        g = divmod(k, T.nc)
        sl, d2 = window(T.h.shape, *g, int(1500 / DX))
        zs = T.zone[sl][(d2 <= 1500 ** 2) & T.main[sl]]
        zs = zs[zs != WATER]
        z = int(np.bincount(zs).argmax()) if zs.size else PLAIN
        dg = dist_to([g], T.h.shape)
        near = np.where(dg <= 3000, np.exp(-(dg / 1800) ** 2), 0.0)
        ok = False
        for t in usable(FILL.get(z, FILL[PLAIN])):
            if P.place(t, 1, near=near, quiet=True):
                c = P.placed[t][-1][:2]
                added.append((t, c, ZONE_NAMES.get(z, "?")))
                log(f"  dead zone {d.flat[k] / 1000:.1f} km from anything ({ZONE_NAMES.get(z, '?')}): "
                    f"+{t} at {T.xy(*c)}")
                ok = True
                break
        if not ok and dead_only:                 # no road reaches it from a town: ship-served from its shore
            P.ship_land, P._landing = (dg <= 3000) & T.main & ~P.approach & ~T.wet, None
            for t in usable(FILL.get(z, FILL[PLAIN])):
                if P.place(t, 1, near=near, quiet=True, site="island"):
                    c = P.placed[t][-1][:2]
                    added.append((t, c, ZONE_NAMES.get(z, "?")))
                    log(f"  dead zone {d.flat[k] / 1000:.1f} km from anything ({ZONE_NAMES.get(z, '?')}), no road "
                        f"from a town: +{t} at {T.xy(*c)}, by ship from its shore")
                    ok = True
                    break
            P.ship_land, P._landing = None, None
            if not ok and P.placed["fishing_grounds"] and T.d_sea[g] <= 2000:   # a rocky headland: its fishing
                if P.place("fishing_grounds", 1, near=np.where(dg <= 2500, np.exp(-(dg / 1200) ** 2), 0.0),
                           quiet=True):
                    c = P.placed["fishing_grounds"][-1][:2]
                    added.append(("fishing_grounds", c, ZONE_NAMES.get(z, "?")))
                    log(f"  dead zone {d.flat[k] / 1000:.1f} km from anything ({ZONE_NAMES.get(z, '?')}), no land "
                        f"site: +fishing_grounds off it at {T.xy(*c)}")
                    sl, d2 = window(T.h.shape, *g, int(2000 / DX))
                    tried[sl] |= d2 <= 2000 ** 2     # (water industries do not count as cover: move on)
        if not ok:
            sl, d2 = window(T.h.shape, *g, int(2000 / DX))
            tried[sl] |= d2 <= 2000 ** 2
    # (4) regions still thinly served
    if not dead_only:
        region_pass(lambda x: x["share"] < 0.8, 3)
    return added


# --------------------------------------------------------------------------
# chain links: route distance input -> processor and producer -> town

def chain_links(T, R, towns, industries):
    """For every processor and input group: the nearest input by chain route
    (length, straight, ratio); for every town need: the nearest producer."""
    by = {}
    for it in industries:
        by.setdefault(it["tag"], []).append(it)
    links = []

    def nearest(group, c):
        land = [it["ij"] for t in group for it in by.get(t, []) if not INDUSTRIES[t]["water"]]
        water = [it["ij"] for t in group for it in by.get(t, []) if INDUSTRIES[t]["water"]]
        if not land and not water:
            return None
        cost, L, member = R.chain_field(land, water)
        m = int(member[c])
        if m < 0:
            return dict(src=None, L=float("inf"), D=float("nan"), ratio=float("inf"))
        s = divmod(m, T.nc)
        tag = next(it["tag"] for t in group for it in by.get(t, []) if it["ij"] == s)
        D = cdist(s, c)
        ship = bool(T.mass_lab[s] and T.mass_lab[s] != T.mass_lab[c])
        return dict(src=s, tag=tag, L=float(L[c]), D=D, ratio=float(L[c]) / max(D, 1.0), ship=ship)

    for it in industries:
        for g in INDUSTRIES[it["tag"]]["needs"]:
            r = nearest(g, it["ij"])
            if r:
                links.append(dict(kind="input", dst=it["tag"], dst_ij=it["ij"], grp="/".join(g), **r))
    for t in towns:
        for c in t.get("needs", {}).values():
            r = nearest((TOWN_CARGOS[c][2],), t["ij"])
            if r:
                links.append(dict(kind="supply", dst=t["name"], dst_ij=t["ij"], grp=c, **r))
    return links


def log_links(links):
    log("\nchain links (route over the terrain: road grade <= 10 %, short bridges, range and hills dearer, "
        f"ship + landing for water inputs and between landmasses; ratio > {CHAIN_FLAG} flagged)")
    for ln in links:
        flag = "  <-- RATIO" if ln["ratio"] > CHAIN_FLAG else ""
        if ln["src"] is None:
            log(f"  {ln['dst']:<18} <- {ln['grp']:<28} NO ROUTE{flag}")
            continue
        log(f"  {ln['dst']:<18} <- {ln['tag'] if ln['kind'] == 'input' else ln['grp'] + ' (' + ln['tag'] + ')':<28}"
            f" route {ln['L'] / 1000:5.1f} km, straight {ln['D'] / 1000:5.1f} km, ratio {ln['ratio']:4.2f}{flag}"
            + ("  (by ship from another landmass)" if ln.get("ship") else ""))
    inp = [ln for ln in links if ln["kind"] == "input" and ln["src"] is not None]
    if inp:
        Ls = np.array([ln["L"] for ln in inp]) / 1000
        log(f"  input links: {len(inp)}, route {Ls.min():.1f}-{np.median(Ls):.1f}-{Ls.max():.1f} km (min-median-max), "
            f"{sum(ln['ratio'] > CHAIN_FLAG for ln in inp)} flagged")


def feed_links(T, R, industries, links, users=None):
    """Links from every land input to the nearest processor taking it (by
    chain route), where chain_links (the nearest input of each processor)
    has none - an island's quarry feeds the cement plant even when another
    quarry is nearer to it."""
    have = {(ln["src"], ln["dst_ij"]) for ln in links if ln["src"] is not None}
    out = []
    for it in industries:
        if INDUSTRIES[it["tag"]]["water"]:
            continue
        us = [u for u in users or industries if any(it["tag"] in g for g in INDUSTRIES[u["tag"]]["needs"])]
        if not us:
            continue
        cost, L, _ = R.chain_field([it["ij"]])
        u = min(us, key=lambda u: float(cost[u["ij"]]))
        if np.isfinite(cost[u["ij"]]) and (it["ij"], u["ij"]) not in have:
            D = cdist(it["ij"], u["ij"])
            out.append(dict(kind="input", dst=u["tag"], dst_ij=u["ij"], grp=it["tag"], src=it["ij"], tag=it["tag"],
                            L=float(L[u["ij"]]), D=D, ratio=float(L[u["ij"]]) / max(D, 1.0), feed=True))
    return out


def cross_links(T, R, industries, links):
    """Cross-region links: those of chain_links, plus feed_links of the
    inputs in regions that have none yet."""
    cross = region_links(T, links)
    linked = {r["id"] for _, a, b in cross for r in (a, b)}
    rest = [it for it in industries if int(T.region[it["ij"]]) not in linked]
    return cross + region_links(T, feed_links(T, R, rest, links, industries)) if rest else cross


def region_links(T, links):
    """The chain links whose ends lie in two different land regions:
    [(link, source region, destination region)] (sea industries apart)."""
    out = []
    for ln in links:
        if ln["src"] is None or not np.isfinite(ln["L"]):
            continue
        a, b = region_of(T, ln["src"]), region_of(T, ln["dst_ij"])
        if a is not None and b is not None and a is not b:
            out.append((ln, a, b))
    return out


def link_regions(T, R, P, towns, industries, economy, supply, balanced=False):
    """Every region worth a visit in a chain with another region: a region
    with towns but no cross-region link switches one town need (industrial
    first) to a tier-0 cargo whose every producer lies in other regions,
    the nearest by route (balanced: a town elsewhere with that need takes
    the old one, so the towns per cargo stay as the game balances them);
    a region with neither towns nor industries gets
    one raw input of a processor placed elsewhere (an island site when its
    land has no town). Returns True when industries were added."""
    links = chain_links(T, R, towns, industries)
    cross = cross_links(T, R, industries, links)
    linked = {r["id"] for _, a, b in cross for r in (a, b)}
    have = set(count_by_tag(industries))
    added = False
    for r in T.reg:
        if not r["worth"] or r["id"] in linked:
            continue
        on = [t for t in towns if int(T.region[t["ij"]]) == r["id"]]
        if on:
            best = None
            for t in on:
                for cat in ("ind", "com"):
                    for k, (lu, tier, src) in sorted(TOWN_CARGOS.items()):
                        if (lu != cat or tier or src not in have or k not in ECON_REQ[economy]
                                or k in ECONOMY_HIDDEN[economy] or k == t["needs"].get(cat)):
                            continue
                        prod = [it for it in industries if it["tag"] == src]
                        if any(region_of(T, it["ij"]) in (r, None) for it in prod):
                            continue                 # (a local or offshore producer would serve it)
                        L = supply(t, src)
                        if np.isfinite(L) and (best is None or (cat == "com", L) < (best[0] == "com", best[1])):
                            best = (cat, L, t, k)
            if best:
                cat, L, t, k = best
                old = t["needs"].get(cat)
                mates = [u for u in towns if balanced and old and u is not t and u["needs"].get(cat) == k
                         and int(T.region[u["ij"]]) != r["id"]]
                log(f"  {r['name']}: {t['name']} needs {k} instead of {old or '-'} (made in another "
                    f"region, route {L / 1000:.1f} km)")
                t["needs"][cat] = k
                if mates:
                    u = min(mates, key=lambda u: supply(u, TOWN_CARGOS[old][2]))
                    u["needs"][cat] = old
                    log(f"    {u['name']} needs {old} instead of {k} (the towns per cargo stay balanced)")
                linked.add(r["id"])
            continue
        if any(int(T.region[it["ij"]]) == r["id"] for it in industries):
            continue
        island = bool(T.islands[r["mask"]].mean() > 0.5)
        if not island and P.approach[r["mask"]].mean() < 0.05:   # a ridge side roads hardly reach: by ship
            T.islands |= r["mask"] & ~T.wet
            P._landing, island = None, True
        feeds = sorted({m for k in have for g in INDUSTRIES[k]["needs"] for m in g
                        if not INDUSTRIES[m]["water"] and not INDUSTRIES[m]["needs"]}, key=lambda m: len(P.placed[m]))
        for m in feeds:
            if P.place(m, 1, near=r["mask"].astype(float), quiet=True, site="island" if island else ""):
                log(f"  {r['name']}: +{m} for a processor in another region, at {T.xy(*P.placed[m][-1][:2])}")
                added = True
                break
    return added


def log_interaction(T, R, towns, industries, links):
    """Interaction summary: regions, every cross-region chain link (from ->
    to, cargo, by ship / over the pass / round the ridge), regions left
    without one. Returns the cross-region links."""
    cross = cross_links(T, R, industries, links)
    log(f"\ninteraction regions ({len(T.reg)}): " + "; ".join(
        f"{r['name']} {r['km2']:.0f} km^2, {sum(int(T.region[t['ij']]) == r['id'] for t in towns)} towns, "
        f"{sum(int(T.region[it['ij']]) == r['id'] for it in industries)} industries" for r in T.reg))
    for ln, a, b in cross:
        if a["mass"] != b["mass"] or not a["mass"]:
            how = "by ship"
        else:                                # same landmass, two sides of the ridge: the road over or round it
            rt = R.route(ln["src"], ln["dst_ij"])
            hm = max((float(T.h[c]) for c in rt["path"]), default=0.0)
            sealed = getattr(T, "ridges", {}).get(int(a["mass"]), {}).get("level", 9) <= 1
            how = (("by ship round the island (or a tunnel)" if sealed else "no road (ship or tunnel)")
                   if not np.isfinite(rt["length"]) else
                   f"over the pass ({hm:.0f} m)" if hm >= max(120.0, 0.5 * a["crest"]) else "round the ridge")
        what = (f"{ln['tag']} -> {ln['dst']}" if ln["kind"] == "input" else f"{ln['grp']} ({ln['tag']}) -> {ln['dst']}")
        log(f"  {a['name']:>24} -> {b['name']:<24} {what:<40} {how}, route {ln['L'] / 1000:.1f} km")
        ln["cross"] = how
    sea = sum(ln["src"] is not None and region_of(T, ln["src"]) is None for ln in links)
    linked = {r["id"] for _, a, b in cross for r in (a, b)}
    left = [r["name"] for r in T.reg if r["worth"] and r["id"] not in linked]
    log(f"  {len(cross)} cross-region links, {sea} from offshore industries; "
        + (f"regions without a cross-region link: {', '.join(left)}" if left else "every region has one"))
    return cross


def log_mst(towns, edges, res):
    log(f"\nstreet connections (editor: Euclidean MST of the towns, Prim): {len(edges)} edges; checks: road route "
        f"<= {ROUTE['ratio']} x straight + {ROUTE['slack'] / 1000:.0f} km (grade <= {ROUTE['grade'] * 100:.0f} %, "
        f"bridges <= {ROUTE['bridge']:.0f} m); with > {ROUTE['water_run']:.0f} m of water on the straight line the "
        f"road must stay within x{ROUTE['detour']} + 200 m (a short bridge near the line)")
    w = max([10] + [len(t["name"]) for t in towns])
    road = [(e, r) for e, r in zip(edges, res) if not r.get("sea")]
    for (a, b), r in road:
        st = "ok" if r["ok"] else "FAIL: " + "; ".join(r["why"])
        if r["ok"] and r.get("round"):
            st += " (water on the line, land route round it (unverified in the editor))"
        elif r["ok"] and r["warn"]:
            st += (" (water on the line, bridged close by)" if r["water"] > ROUTE["water_run"]
                   else " (low banks < 2 m at a crossing)")
        log(f"  {towns[a]['name']:>{w}} - {towns[b]['name']:<{w}} {r['D'] / 1000:5.2f} km, water run "
            f"{r['water']:4.0f} m, route {r['L'] / 1000:5.2f} km (x{r['ratio']:.2f})"
            + (f", bridge {r['bridge']:.0f} m" if r["bridge"] else "") + f"  {st}")
    ok = sum(r["ok"] for _, r in road)
    if road:
        log(f"  {ok}/{len(road)} {'road ' if len(road) < len(res) else ''}edges pass; longest water run "
            f"{max(r['water'] for _, r in road):.0f} m, route ratio max {max(r['ratio'] for _, r in road):.2f}")
    sea = [(e, r) for e, r in zip(edges, res) if r.get("sea")]
    if sea:
        log(f"  sea / ridge links (towns on different landmasses, or on two sides of a ridge no road crosses: "
            f"the editor finds no road and skips the edge, 'NOT connected'; ships and ferries, or the player's "
            f"pass road / tunnel, serve them): {len(sea)}")
        for (a, b), r in sea:
            log(f"  {towns[a]['name']:>{w}} ~ {towns[b]['name']:<{w}} {r['D'] / 1000:5.2f} km, "
                + ((f"across the ridge, road {r['L'] / 1000:.1f} km (x{r['ratio']:.1f})" if np.isfinite(r["L"])
                    else "across the ridge, no road") + (" - ridge link (by design)" if r.get("by_design") else "")
                   if r.get("ridge") else f"{r['water']:4.0f} m of sea on the line"))


def log_masses(T, towns, res, edges):
    """Towns per landmass and whether each landmass's towns are connected
    through its own street MST edges."""
    if len({int(T.mass_lab[t["ij"]]) for t in towns}) < 2 and len(T.masses) < 2:
        return
    split = mst_split(T, [t["ij"] for t in towns], res, edges)
    log(f"\nlandmasses (land joined by bridges <= {BRIDGE:.0f} m): {len(T.masses)} with towns; "
        + ("each landmass's towns connected by its own street edges" if not split else
           f"{split} extra network part(s) - a landmass's (or ridge side's) towns are split"))
    for k, ms in sorted(T.masses.items(), key=lambda kv: -kv[1]["km2"]):
        on = [t for t in towns if T.mass_lab[t["ij"]] == k]
        log(f"  {ms['kind']:<6} {ms['km2']:6.1f} km^2: {len(on):>2} towns ({', '.join(t['name'] for t in on)})")
    rest = ~T.wet & ~T.main
    log(f"  island land without towns: {rest.sum() * DX * DX / 1e6:.1f} km^2")


# --------------------------------------------------------------------------
# output

def lua_text(industries, towns):
    num = lambda v: f"{v:.6g}"
    L = ["function data()", "return { ", "\t\tindustries = {"]
    for it in industries:
        spec = INDUSTRIES[it["tag"]]
        L += ["\t\t\t{ ", f"\t\t\t\tangle = {num(it['angle'])},", f'\t\t\t\tfileName = "{spec["file"]}",',
              f"\t\t\t\tonWater = {'true' if spec['water'] else 'false'},", "\t\t\t\tposition = { ",
              f"\t\t\t\t\tx = {it['x']},", f"\t\t\t\t\ty = {it['y']},", "\t\t\t\t},",
              f'\t\t\t\ttag = "{it["tag"]}",', "\t\t\t},"]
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
        L += ["\t\t\t\t},", f'\t\t\t\tname = "{name}",', "\t\t\t\tposition = { ",
              f"\t\t\t\t\tx = {t['x']},", f"\t\t\t\t\ty = {t['y']},", "\t\t\t\t},",
              f"\t\t\t\tsizeFactors = {{ {sf}, }},", "\t\t\t},"]
    L += ["\t\t},", "\t}", "end"]
    return "\r\n".join(L)


def read_lua(T, path):
    """Towns and industries of a towns_industries file (editor export or ours)."""
    s = open(path, encoding="utf-8", errors="replace").read()
    ti = s.find("towns =")
    inds = []
    for m in re.finditer(r'angle = (\S+?),\s*fileName = "::/industries/(\w+)/.*?x = (-?[\d.]+),\s*y = (-?[\d.]+)',
                         s[:ti], re.S):
        x, y = float(m.group(3)), float(m.group(4))
        if m.group(2) in INDUSTRIES:
            inds.append(dict(tag=m.group(2), x=x, y=y, ij=T.cell(x, y), angle=float(m.group(1)), level=0, site=""))
    towns = []
    needs = {}                               # town name -> {com, ind} start needs (first cargo of each)
    for m in re.finditer(r'landUse2CargoNeedsCategories = \{(.*?)\n\t\t\t\t\},\s*name = "((?:[^"\\]|\\.)*)"',
                         s[ti:], re.S):
        needs[m.group(2)] = {k: c for k, c in re.findall(r'(com|ind) = \{\s*\{\s*"(\w+)"', m.group(1))
                             if c in TOWN_CARGOS}
    for m in re.finditer(r'name = "((?:[^"\\]|\\.)*)",\s*position = \{\s*x = (-?[\d.]+),\s*y = (-?[\d.]+),.*?'
                         r'sizeFactors = \{([^}]*)\}', s[ti:], re.S):
        x, y = float(m.group(2)), float(m.group(3))
        sf = [float(v) for v in m.group(4).replace(",", " ").split()]
        towns.append(dict(name=m.group(1), x=x, y=y, ij=T.cell(x, y), size=sf or [1, 1, 1], kind="?", note="",
                          needs=needs.get(m.group(1), {}), coastal=False))
    return towns, inds


def load_font(size, bold=False):
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in names:
        for cand in (fonts_dir / name, name):
            try:
                return ImageFont.truetype(str(cand), size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def marker_kind(tag):
    rule = INDUSTRIES[tag]["rule"]
    if INDUSTRIES[tag]["water"]:
        return "diamond"
    return "triangle" if rule in HILL_RULES else "square" if rule in FIELD_RULES else "circle"


def draw_marker(d, x, y, kind, colour, r):
    ol = (255, 255, 255) if sum(colour) < 200 else (0, 0, 0)
    if kind == "square":
        d.rectangle([x - r, y - r, x + r, y + r], fill=colour, outline=ol, width=2)
    elif kind == "circle":
        d.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], fill=colour, outline=ol, width=2)
    elif kind == "diamond":
        d.polygon([(x, y - r - 2), (x + r + 2, y), (x, y + r + 2), (x - r - 2, y)], fill=colour, outline=ol, width=2)
    else:
        d.polygon([(x, y - r - 3), (x + r + 2, y + r), (x - r - 2, y + r)], fill=colour, outline=ol, width=2)


def dashed(d, a, b, fill, width, on=16, off=10):
    """Dashed line from a to b (screen px)."""
    L = math.dist(a, b)
    t = 0.0
    while t < L:
        t1 = min(L, t + on)
        d.line([(a[0] + (b[0] - a[0]) * t / L, a[1] + (b[1] - a[1]) * t / L),
                (a[0] + (b[0] - a[0]) * t1 / L, a[1] + (b[1] - a[1]) * t1 / L)], fill=fill, width=width)
        t += on + off


PLATEAU_RING = (255, 140, 0)
ISLAND_RING = (0, 230, 255)
EDGE_OK, EDGE_WARN, EDGE_BAD = (255, 255, 255), (255, 200, 0), (255, 40, 40)


def render(T, towns, industries, path, title, edges=(), res=(), links=(), cov=None, sites=(), cross=()):
    """Shaded map under a header (title + legends): dead zones tinted red,
    street MST (white = ok, amber = low banks, red = fails; thin = the road
    route), chain links (thin, coloured by processor), towns as white discs
    sized by their mean size factor with the site-type letter, industries
    as markers (square = fields, triangle = hills, circle = processing,
    diamond = water; orange ring = plateau site). Interaction regions:
    their borders (yellow) and names, cross-region links (magenta, dashed)."""
    step = max(1, math.ceil((T.n - 1) / 2048))           # preview <= ~2049 px
    rgb = colorize(T.hf[::step, ::step], PX_FINE * step).astype(np.float32)
    if cov is not None:                                   # dead zones
        land = T.main.copy()
        for isl in T.islets if T.theme == "islands" else ():      # (islands theme: islets too)
            land |= isl["mask"]
        dz = (cov["d"] > COVER_R) & land
        dz = np.repeat(np.repeat(dz, C // step if C >= step else 1, 0), C // step if C >= step else 1, 1)
        dz = dz[:rgb.shape[0], :rgb.shape[1]]
        pad = np.zeros(rgb.shape[:2], bool)
        pad[:dz.shape[0], :dz.shape[1]] = dz
        rgb[pad] = rgb[pad] * 0.55 + np.array([220, 40, 40]) * 0.45
    regs = getattr(T, "reg", None) or []
    if regs:                                              # region borders on land
        g = T.region
        rim = np.zeros(g.shape, bool)
        for sl_a, sl_b in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
            rim[sl_a] |= (g[sl_a] != g[sl_b]) & (g[sl_a] > 0) & (g[sl_b] > 0)
        f = max(1, C // step)
        rim = np.repeat(np.repeat(rim, f, 0), f, 1)[:rgb.shape[0], :rgb.shape[1]]
        rgb[:rim.shape[0], :rim.shape[1]][rim] = REGION_LINE
    mp = Image.fromarray(rgb.astype(np.uint8))
    f_town, f_ind, f_title = load_font(22, bold=True), load_font(16), load_font(24, bold=True)
    f_let = load_font(15, bold=True)
    probe = ImageDraw.Draw(mp)
    rows = [("town (size; letter = site type)", None)] + [
        (f"{INDUSTRIES[k]['label']} x{c}", k) for k, c in count_by_tag(industries).items()]
    if any(it["site"] == "plateau" for it in industries):
        rows.append(("plateau site", "plateau"))
    if any(it["site"] == "island" for it in industries):
        rows.append(("island site", "island"))
    kinds = list(dict.fromkeys(t["kind"] for t in towns))
    rows2 = [(f"{SITES[k][1]} {SITES[k][0]}", "site:" + k) for k in SITES if k in kinds]
    rows2 += [("street MST ok", "e:ok"), ("ok, water / low-bank crossing", "e:warn"), ("fails", "e:bad")]
    if any(r.get("sea") for r in res):
        rows2.append(("sea link (ships)", "e:sea"))
    if any(r.get("ridge") for r in res):
        rows2.append(("ridge link (by design / route too long)", "e:ridge"))
    if regs:
        rows2 += [("region border", "e:region"), ("cross-region input / supply", "e:cross")]
    rows2 += [("road route", "e:route"),
              ("chain link", "e:chain"), (f"> {COVER_R / 1000:.1f} km from anything", "e:dead")]
    lines, x = [[]], 14
    for group in (rows, rows2):
        if lines[-1]:
            lines.append([])
            x = 14
        for text, tag in group:                 # wrap the legend
            w = 26 + probe.textlength(text, font=f_ind) + 22
            if x + w > mp.width - 14:
                lines.append([])
                x = 14
            lines[-1].append((x, text, tag))
            x += w
    top = 48 + 26 * len(lines)
    img = Image.new("RGB", (mp.width, mp.height + top), (20, 20, 20))
    img.paste(mp, (0, top))
    d = ImageDraw.Draw(img, "RGBA")
    pxc = lambda c: (c[1] * DX / (PX_FINE * step), top + c[0] * DX / (PX_FINE * step))
    px = lambda x, y: ((x + T.half) / (PX_FINE * step), top + (T.half - y) / (PX_FINE * step))
    boxes = []                               # occupied screen boxes (markers, labels)
    overlaps = lambda b: any(b[0] < c[2] and c[0] < b[2] and b[1] < c[3] and c[1] < b[3] for c in boxes)

    def label(x, y, r, text, font, sw):
        """Right, left, above or below the marker, whichever is free first."""
        w, h = d.textlength(text, font=font), font.size * 1.15
        cands = [(x + r + 4, y - h / 2), (x - r - 4 - w, y - h / 2), (x - w / 2, y - r - 2 - h),
                 (x - w / 2, y + r + 2)]
        cands = [(tx, ty) for tx, ty in cands if 2 <= tx and tx + w <= img.width - 2 and top <= ty]
        tx, ty = next(((tx, ty) for tx, ty in cands if not overlaps((tx, ty, tx + w, ty + h))),
                      cands[0] if cands else (x + r + 4, y - h / 2))
        boxes.append((tx, ty, tx + w, ty + h))
        d.text((tx, ty), text, fill=(255, 255, 255), font=font, stroke_width=sw, stroke_fill=(0, 0, 0))

    for s in sites:                          # debug: all candidate sites
        x, y = pxc(s["ij"])
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(255, 255, 255, 140), width=1)
        d.text((x + 8, y - 8), SITES[s["kind"]][1], fill=(255, 255, 255, 160), font=f_ind)
    for ln in links:
        if ln["src"] is None or ln["kind"] != "input":
            continue
        col = INDUSTRIES[ln["dst"]]["colour"] if ln["dst"] in INDUSTRIES else (255, 255, 255)
        d.line([pxc(ln["src"]), pxc(ln["dst_ij"])], fill=tuple(col) + (150,), width=2)
    sup = {}                                 # supply links: one line per producer and receiving region
    for ln, a, b in cross:
        if ln["kind"] == "input":
            dashed(d, pxc(ln["src"]), pxc(ln["dst_ij"]), CROSS_LINK + (230,), 3, 10, 6)
        else:
            sup.setdefault((ln["src"], b["id"]), []).append(ln["dst_ij"])
    for (src, _), dst in sup.items():
        dashed(d, pxc(src), pxc((sum(c[0] for c in dst) / len(dst), sum(c[1] for c in dst) / len(dst))),
               CROSS_LINK + (140,), 2, 6, 6)
    for r in regs:
        if r["kind"] == "islets":
            continue
        x, y = pxc(r["centre"])
        d.text((x - d.textlength(r["name"], font=f_ind) / 2, y - 30), r["name"], fill=REGION_LINE,
               font=f_ind, stroke_width=2, stroke_fill=(0, 0, 0))
    for (a, b), r in zip(edges, res):
        if r.get("sea"):
            dashed(d, px(towns[a]["x"], towns[a]["y"]), px(towns[b]["x"], towns[b]["y"]),
                   (RIDGE_LINK if r.get("ridge") else SEA_LINK) + (230,), 4)
            continue
        if r["path"]:
            d.line([pxc(c) for c in r["path"][::3]] + [pxc(r["path"][-1])], fill=(255, 255, 255, 110), width=2)
        col = EDGE_BAD if not r["ok"] else EDGE_WARN if r["warn"] else EDGE_OK
        d.line([px(towns[a]["x"], towns[a]["y"]), px(towns[b]["x"], towns[b]["y"])], fill=col + (230,), width=4)
    for t in towns:
        x, y = px(t["x"], t["y"])
        r = TOWN["r_fp"] / (PX_FINE * step)
        d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255), width=2)
    marks = []
    for it in industries:
        x, y = px(it["x"], it["y"])
        if it["site"] in ("plateau", "island"):
            d.ellipse([x - 17, y - 17, x + 17, y + 17], outline=PLATEAU_RING if it["site"] == "plateau"
                      else ISLAND_RING, width=4)
        draw_marker(d, x, y, marker_kind(it["tag"]), INDUSTRIES[it["tag"]]["colour"], 9)
        marks.append((x, y, 18 if it["site"] else 12, it.get("name") or INDUSTRIES[it["tag"]]["label"], f_ind, 2))
    for t in towns:
        x, y = px(t["x"], t["y"])
        s = sum(t["size"]) / 3
        r = 9 + 4 * s
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255), outline=(0, 0, 0), width=3)
        let = SITES[t["kind"]][1]
        d.text((x - d.textlength(let, font=f_let) / 2, y - 9), let, fill=(0, 0, 0), font=f_let)
        marks.insert(0, (x, y, r, f"{t['name']} {s:.1f}", f_town, 3))
    boxes += [(x - r, y - r, x + r, y + r) for x, y, r, *_ in marks]
    for m in marks:                          # town labels first
        label(*m)
    d.text((14, 10), title, fill=(255, 255, 255), font=f_title)
    for k, line in enumerate(lines):
        y = 58 + 26 * k
        for x, text, tag in line:
            if tag is None:
                d.ellipse([x, y - 8, x + 16, y + 8], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
            elif tag in ("plateau", "island"):
                d.ellipse([x, y - 9, x + 18, y + 9], outline=PLATEAU_RING if tag == "plateau" else ISLAND_RING,
                          width=3)
            elif tag.startswith("site:"):
                d.ellipse([x, y - 9, x + 18, y + 9], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
                let = SITES[tag[5:]][1]
                d.text((x + 9 - d.textlength(let, font=f_let) / 2, y - 9), let, fill=(0, 0, 0), font=f_let)
                text = text[2:]
                d.text((x + 26, y - 10), text, fill=(235, 235, 235), font=f_ind)
                continue
            elif tag.startswith("e:"):
                e = tag[2:]
                if e == "dead":
                    d.rectangle([x, y - 8, x + 18, y + 8], fill=(150, 60, 50))
                elif e in ("sea", "ridge"):
                    dashed(d, (x, y), (x + 20, y), SEA_LINK if e == "sea" else RIDGE_LINK, 4, 6, 4)
                elif e == "cross":
                    dashed(d, (x, y), (x + 20, y), CROSS_LINK, 3, 6, 4)
                elif e == "region":
                    d.line([(x, y), (x + 18, y)], fill=REGION_LINE, width=2)
                else:
                    col, wd = {"ok": (EDGE_OK, 4), "warn": (EDGE_WARN, 4), "bad": (EDGE_BAD, 4),
                               "route": ((170, 170, 170), 2), "chain": ((240, 180, 40), 2)}[e]
                    d.line([(x, y), (x + 18, y)], fill=col, width=wd)
            else:
                draw_marker(d, x + 8, y, marker_kind(tag), INDUSTRIES[tag]["colour"], 7)
            d.text((x + 26, y - 10), text, fill=(235, 235, 235), font=f_ind)
    img.save(path)


def count_by_tag(industries):
    c = {}
    for it in industries:
        c[it["tag"]] = c.get(it["tag"], 0) + 1
    return c


# --------------------------------------------------------------------------
# validation at 4 m: decode the written positions back onto the heightmap

def can_spawn(tag, have):
    """The game spawns a type during play only when one of each of its
    requiredIndustryTags groups is on the map."""
    return all(have & set(g) for g in INDUSTRIES[tag]["needs"])


def validate(T, towns, industries, res, approach, spawn_ok=False, edges=(), economy="all"):
    rows, errors, warns = [], [], []
    for it in industries:                    # only industries the editor map's economy has
        if it["tag"] in ECONOMY_LACKS[economy]:
            errors.append(f"{it['tag']} ({it['x']}, {it['y']}): not in the {economy} economy")
        elif it["tag"] in ECONOMY_IDLE[economy]:
            warns.append(f"{it['tag']} ({it['x']}, {it['y']}): nothing in the {economy} economy takes its cargo")
    hidden = ECONOMY_HIDDEN[economy]
    for t in towns:                          # exactly one commercial + one industrial need, cargo it knows
        nd = t.get("needs", {})
        if sorted(nd) != ["com", "ind"]:
            errors.append(f"town {t['name']} starts with {len(nd)} need(s) ({', '.join(nd.values()) or '-'}); "
                          "the game gives 1 commercial + 1 industrial")
        for cat, c in nd.items():
            if c not in TOWN_CARGOS or TOWN_CARGOS[c][0] != cat or c in hidden:
                errors.append(f"town {t['name']}: {cat} need {c} is not a {cat} cargo of the {economy} economy")
    for t in towns:
        st, bad = site_check(T, t["x"], t["y"], "town", t.get("check", ""))
        rows.append(dict(st, kind="town", level=0))
        errors += [f"town {t['name']} ({t['x']}, {t['y']}): {b}" for b in bad]
    for it in industries:
        st, bad = site_check(T, it["x"], it["y"], it["tag"], it["site"])
        kind = it["tag"] + (" plateau" if it["site"] == "plateau" else "")
        rows.append(dict(st, kind=kind, level=it["level"]))
        errors += [f"{kind} ({it['x']}, {it['y']}): {b}" for b in bad]
        if (not INDUSTRIES[it["tag"]]["water"] and it["site"] != "island" and approach is not None
                and not approach[it["ij"]]):
            warns.append(f"{kind} ({it['x']}, {it['y']}): no road approach to a town within "
                         f"{ROUTE['ratio']} x straight + {ROUTE['slack'] / 1000:.0f} km")
    # spacing and chains
    for a in range(len(towns)):
        for b in range(a + 1, len(towns)):
            dd = math.dist((towns[a]["x"], towns[a]["y"]), (towns[b]["x"], towns[b]["y"]))
            vil = bool({"village", "village_r"} & {towns[a].get("check"), towns[b].get("check")})
            if dd < (TOWN["village"]["spacing"] if vil else TOWN["min_spacing"]) - DX:
                errors.append(f"towns {towns[a]['name']} and {towns[b]['name']} only {dd:.0f} m apart")
    for it in industries:
        for t in towns:
            dd = math.dist((it["x"], it["y"]), (t["x"], t["y"]))
            if dd < town_gap(t, it["tag"]) - 2 * DX:
                errors.append(f"{it['tag']} only {dd:.0f} m from {t['name']} (size {sum(t['size']) / 3:.1f})")
        if INDUSTRIES[it["tag"]]["water"] and T.harbours:
            if float(T.d_harbour[T.cell(it["x"], it["y"])]) < HARBOUR_GAP - DX:
                errors.append(f"{it['tag']} ({it['x']}, {it['y']}) in the deep harbour basin")
    for a in range(len(industries)):
        for b in range(a + 1, len(industries)):
            A, B = industries[a], industries[b]
            if (T.theme == "islands" and "island" in (A["site"], B["site"])
                    and INDUSTRIES[A["tag"]]["water"] != INDUSTRIES[B["tag"]]["water"]):
                continue                     # an islet's site and fishing grounds off it (as Placer.excluded)
            if math.dist((A["x"], A["y"]), (B["x"], B["y"])) < IND_GAP - DX:
                errors.append(f"{A['tag']} and {B['tag']} closer than {IND_GAP:.0f} m")
    have = set(count_by_tag(industries))
    for tag in have:
        for g in INDUSTRIES[tag]["needs"]:
            if not have & set(g):
                errors.append(f"{tag} placed without any of {g}")
    for t in towns:
        for c in t["needs"].values():
            src = TOWN_CARGOS[c][2]
            if src not in have and not (spawn_ok and can_spawn(src, have)):
                errors.append(f"town {t['name']} needs {c} but no {src} is placed (or can spawn)")
            if TOWN_CARGOS[c][1] > 1 or (TOWN_CARGOS[c][1] == 1 and sum(t["size"]) / 3 < 1.8):
                errors.append(f"town {t['name']} (size {sum(t['size']) / 3:.1f}) starts with tier-"
                              f"{TOWN_CARGOS[c][1]} need {c}")
    for r in res:
        if not r["ok"] and not r.get("sea"):
            errors.append("street MST edge fails: " + "; ".join(r["why"]))
        elif hasattr(T, "ridges") and r.get("ridge") and not r.get("by_design"):
            errors.append("street MST edge the editor cannot build: " + "; ".join(r["why"]))
    split = mst_split(T, [t["ij"] for t in towns], res, edges)
    if split:
        errors.append(f"{split} extra part(s) in the street network: a landmass's (or ridge side's) towns are not "
                      "connected by passing edges")
    return rows, errors, warns


def summary(rows, towns, industries):
    log(f"\n{'type':<24}{'n':>3}  {'elev m min/mean/max':>21}  {'fp slope % mean/max':>20}"
        f"  {'rough':>5}  {'d sea km':>11}  {'d town km':>9}  {'relax':>5}  {'rise m':>6}")
    tpos = np.array([(t["x"], t["y"]) for t in towns], float).reshape(-1, 2)
    kinds = ["town"] + [k for tag in INDUSTRIES for k in (tag, tag + " plateau")]
    for k in kinds:
        R = [r for r in rows if r["kind"] == k]
        if not R:
            continue
        h = np.array([r["h"] for r in R])
        s = np.array([r["slope"] for r in R]) * 100
        ro = np.array([r["rough"] for r in R])
        ds = np.array([r["d_sea"] for r in R]) / 1000
        dt = "-"
        if k != "town" and len(tpos):
            pl = k.endswith(" plateau")
            pts = np.array([(it["x"], it["y"]) for it in industries
                            if it["tag"] == k.split()[0] and (it["site"] == "plateau") == pl], float)
            dmin = np.sqrt(((pts[:, None] - tpos[None]) ** 2).sum(-1)).min(1) / 1000
            dt = f"{dmin.min():.1f}-{dmin.max():.1f}"
        lv = max(r["level"] for r in R)
        rise = f"{np.mean([r['rise'] for r in R]):.0f}" if k.endswith(" plateau") else "-"
        log(f"{k:<24}{len(R):>3}  {h.min():>7.1f}/{h.mean():>6.1f}/{h.max():>6.1f}  "
            f"{s.mean():>13.1f}/{s.max():>5.1f}  {ro.mean():>5.2f}  {ds.min():>5.2f}-{ds.max():<5.2f}  {dt:>9}"
            f"  {lv:>5}  {rise:>6}")


def log_towns(T, towns):
    w = max([11] + [len(t["name"]) + 1 for t in towns])
    v = max([19] + [len(SITES[t["kind"]][0]) + 1 for t in towns])
    log(f"\n{'town':<{w}}{'site type':<{v}}{'size':>5}  {'h m':>5}  {'sea km':>6}  {'province':<8}  "
        f"{'needs (com + ind)':<20}  why")
    for t in sorted(towns, key=lambda t: -sum(t["size"])):
        needs = " + ".join(t.get("needs", {}).values())
        log(f"{t['name']:<{w}}{SITES[t['kind']][0]:<{v}}{sum(t['size']) / 3:>5.1f}  {T.h[t['ij']]:>5.0f}  "
            f"{T.d_sea[t['ij']] / 1000:>6.1f}  {ZONE_NAMES.get(int(T.zone[t['ij']]), '-'):<8}  {needs:<20}  "
            f"{t['note']}")


def log_demand(need_count, chains, counts):
    log("demand (game: industries from the towns' cargo needs; count = DEMAND_K x towns x cargoRequiredIndustries "
        f"weight, K = {DEMAND_K}, a shared type counted once):")
    for c, n in sorted(need_count.items(), key=lambda kv: -kv[1]):
        log(f"  {c:<11} {n:>2} towns -> " + ", ".join(f"{t} {v:.2f}" for t, v in chains[c]))
    log("  industries: " + ", ".join(f"{t} {v}" for t, v in counts.items() if v)
        + f" = {sum(counts.values())}")


def log_names(industries):
    log("\nindustry names: the game names industries itself (\"<name-list town> <type>\"); the import has no "
        "name field. Suggested names after the nearest town, to rename them in the industry window:")
    for it in industries:
        log(f"  {it.get('name', it['tag']):<34} {it['tag']:<17} ({it['x']}, {it['y']})")


def nn_stats(towns):
    P = np.array([(t["x"], t["y"]) for t in towns], float)
    if len(P) < 2:
        return "-"
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(D, np.inf)
    nn = D.min(1)
    return f"nearest-neighbour distance min {nn.min():.0f} m, mean {nn.mean():.0f} m"


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="map prefix, e.g. out/test/claude_s19")
    ap.add_argument("--towns", type=int, help="number of towns, a cap (default: the game's default for the map "
                                              "size, floor(0.4 * floor(0.2 * km^2)): Large 16, Very Large 21)")
    ap.add_argument("--target", type=int, help="settlements to aim for (<= --towns): after the town sites, the best "
                                               "extra logical villages (coastal fishing, valley-mouth, plain, upland) "
                                               "up to this, never filler (default: islands theme 13, accepting "
                                               "11-14; other themes none - towns at their sites up to --towns)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="output prefix (default: the --map prefix)")
    ap.add_argument("--count", nargs="*", default=[], metavar="TAG=N",
                    help="industry counts, e.g. --count farm=4 iron_ore_mine=1 coal_mine=1 steel_mill=1; "
                         "tags: " + ", ".join(INDUSTRIES))
    ap.add_argument("--economy", choices=sorted(ECONOMY_HIDDEN),
                    help="economy of the editor map: only its industries are placed and town needs use only cargo "
                         "it knows (default by theme: islands tropic - the climate's own economy, no brewery, "
                         "brickworks, cement plant, clay pit, paper mill, printing; oil well / sand pit only where "
                         "no oil platform / sand dredger site exists; no quarry (nothing takes stone) - ria coast "
                         "all: the editor map is created with All industries)")
    ap.add_argument("--needs", choices=("balanced", "legacy"),
                    help="town start needs: balanced (default; as the game hands them out: 1 commercial + 1 "
                         "industrial tier-0 cargo per town, the towns per cargo differing by at most one, supply "
                         "near the town only breaking ties) or legacy (the ria-coast default: weighted draw by "
                         "supply, balance damping)")
    ap.add_argument("--industries", choices=("demand", "raw", "starter", "all"), default="demand",
                    help="which industries to place (default demand: as the game does - the chains of the "
                         "towns' starting needs, in the game's counts, nothing else. raw: the primary "
                         "resources only - farms, "
                         "plantations, forests, mines, quarry, clay/sand pits, oil, fishing, sand dredger; the "
                         "game spawns the processors during play. starter: raw + saw mill, refinery, brickworks, "
                         "cement plant (the tier-0 processors). all: every chain, the full placement)")
    ap.add_argument("--all-industries", action="store_true", help="same as --industries all")
    ap.add_argument("--check", metavar="LUA", help="evaluate an existing towns_industries file instead")
    ap.add_argument("--debug", action="store_true", help="draw all candidate town sites")
    args = ap.parse_args()
    mode = "all" if args.all_industries else args.industries
    keep = set(INDUSTRIES) if mode in ("all", "demand") else set(RAW if mode == "raw" else STARTER)
    counts = {k: (v["count"] if k in keep else 0) for k, v in INDUSTRIES.items()}
    counts.update(SET_COUNTS.get(mode, {}))
    for it in args.count:
        k, v = it.split("=", 1)
        if k not in INDUSTRIES:
            raise SystemExit(f"unknown industry '{k}'; known: {', '.join(INDUSTRIES)}")
        counts[k] = int(v)
    out = args.out or args.map
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    rng = np.random.default_rng(args.seed)

    log(f"analysing {args.map}_heightmap.png")
    T = Terrain(args.map)
    R = Router(T)
    economy = args.economy or THEME_ECONOMY.get(T.theme, "all")
    T.econ, T.off, T.fallback = economy, ECONOMY_LACKS[economy] | ECONOMY_IDLE[economy], ECONOMY_FALLBACK[economy]
    T.stand_in = set(T.fallback.values())
    balanced = (args.needs or ("legacy" if T.theme == "ria_coast" else "balanced")) == "balanced"
    for k in sorted(T.off):
        if counts.get(k):
            log(f"  {k}: not placed - not in the {economy} economy" if k in ECONOMY_LACKS[economy] else
                f"  {k}: not placed - nothing in the {economy} economy takes its cargo")
            counts[k] = 0
    for k, fb in T.fallback.items():         # a stand-in asked for: the primary instead (stand-ins only where it fails)
        if counts.get(fb):
            counts[k], counts[fb] = counts[k] + counts[fb], 0
    if economy != "all":
        log(f"  economy {economy}" + ("" if args.economy else f" (default of the {T.theme} theme)")
            + f": no {', '.join(sorted(T.off))}; stand-ins "
            + ", ".join(f"{b} for {a}" for a, b in T.fallback.items()) + " only where the primary finds no site")
    land_km2 = (~T.wet).sum() * DX * DX / 1e6
    zs = ", ".join(f"{ZONE_NAMES[z]} {(T.zone == z).sum() * DX * DX / 1e6:.0f}" for z in ZONE_NAMES)
    log(f"  {T.n} px = {(T.n - 1) * PX_FINE / 1000:.2f} km, {T.nc} cells @ {DX:.0f} m; land {land_km2:.0f} km^2, "
        f"sea {T.sea.mean() * 100:.0f}%, river water {T.river.sum() * DX * DX / 1e6:.2f} km^2, "
        f"flat land {T.flat.mean() * 100:.0f}%, deep harbours {len(T.harbours)}")
    log(f"  provinces (km^2): {zs}  [{time.time() - T0:.1f} s]")
    if T.theme != "ria_coast" or len(T.masses) > 1:
        log(f"  theme {T.theme}; town landmasses: "
            + ", ".join(f"{m['kind']} {m['km2']:.1f} km^2" for m in sorted(T.masses.values(), key=lambda m: -m["km2"]))
            + f"; other land {(~T.wet & ~T.main).sum() * DX * DX / 1e6:.1f} km^2"
            + (f", {len(T.islets)} islets >= {ISLET_SITE_KM2} km^2" if T.theme == "islands" else "")
            + (", volcano layer" if T.volcano.any() else "") + ("; chain routes ship between landmasses"
                                                                 if R.ship else ""))
    interact = T.theme == "islands" or len(T.masses) > 1     # interaction regions and cross-region chains
    if interact:
        make_regions(T, R)

    if args.check:
        towns, industries = read_lua(T, args.check)
        T.keep_masses({int(T.mass_lab[t["ij"]]) for t in towns})
        for it in industries:                # land industries off the town landmasses: island sites (ship)
            if not INDUSTRIES[it["tag"]]["water"] and not T.main[it["ij"]]:
                it["site"] = "island"
        log(f"\nchecking {args.check}: {len(towns)} towns, {len(industries)} industries; {nn_stats(towns)}")
        edges, res = mst_checks(T, R, [t["ij"] for t in towns])
        log_mst(towns, edges, res)
        log_masses(T, towns, res, edges)
        links = chain_links(T, R, towns, industries)
        log_links([ln for ln in links if ln["kind"] == "input"])
        cross = log_interaction(T, R, towns, industries, links) if interact else ()
        cov = coverage(T, towns, industries)
        log("\ncoverage: " + fmt_cov(cov) + "\n  hill regions: " + fmt_regions(region_cover(T, towns, industries)))
        P = Placer(T, R, towns, rng)
        bad = [it for it in industries if not INDUSTRIES[it["tag"]]["water"] and it["site"] != "island"
               and not P.approach[it["ij"]]]
        log(f"industries without a road approach to a town: {len(bad)}"
            + "".join(f"\n  {it['tag']} ({it['x']:.0f}, {it['y']:.0f})" for it in bad))
        png = f"{out}_check.png"
        render(T, towns, industries, png, f"{Path(args.check).name} (check)", edges, res, links, cov, cross=cross)
        log(f"written: {png}  [{time.time() - T0:.1f} s]")
        return

    n_towns = args.towns if args.towns is not None else int(TOWN["share"] * int(TOWN["density"] * T.km2))
    tgt = (args.target, args.target, args.target) if args.target is not None else THEME_TARGET.get(T.theme)
    if tgt:
        tgt = tuple(min(v, n_towns) for v in tgt)
    log(f"  towns: {n_towns}" + ("" if args.towns is not None else
                                 f" (game default for {T.km2:.0f} km^2: floor(0.4 * floor(0.2 * km^2)))")
        + (f" at most; aiming for {tgt[0]} settlements (accepted {tgt[1]}-{tgt[2]})" if tgt else ""))
    reserved = reserve_plateaus(T, counts, rng) if mode != "demand" else {}
    sites = find_sites(T, R, rng)
    kinds = {}
    for s in sites:
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    log("  candidate town sites: " + ", ".join(f"{SITES[k][0]} {v}" for k, v in kinds.items())
        + f"; passes {len(getattr(T, 'passes', []))}  [{time.time() - T0:.1f} s]")
    picker = TownPicker(T, R, sites, [p[:2] for v in reserved.values() for p in v])
    picker.choose(tgt[0] if tgt else n_towns)
    n_geo = len(picker.chosen)
    if tgt:                              # the best extra logical villages up to the target, no filler
        cands = extra_sites(T, [s_["ij"] for s_ in picker.chosen],
                            THEME_SPACING.get(T.theme, {}).get("extra", (EXTRA["spacing"],))[0])
        kinds = {}
        for s_ in cands:
            kinds[s_["kind"]] = kinds.get(s_["kind"], 0) + 1
        log("  extra village candidates (quality >= "
            f"{EXTRA['q_min']}): " + (", ".join(f"{SITES[k][0]} {v}" for k, v in kinds.items()) or "none"))
        for s_ in picker.extras(cands, tgt[0], n_towns, tgt[2]):
            log(f"  + {SITES[s_['kind']][0]}: {s_['note']}")
        if len(picker.chosen) < tgt[1]:
            left = {}
            for s_ in cands:
                if s_ not in picker.chosen:
                    left[s_["kind"]] = left.get(s_["kind"], 0) + 1
            log(f"  towns: only {len(picker.chosen)} settlements (target {tgt[0]}, accepted {tgt[1]}-{tgt[2]}): "
                f"the logical sites ran out - town sites {n_geo}; extra village candidates left unused (spacing "
                "or a failing street edge): " + (", ".join(f"{SITES[k][0]} {v}" for k, v in left.items()) or "none"))
    else:
        picker.gap_fill(n_towns, (), 1300.0)
    label_island_towns(T, picker.chosen)
    for g in T.keep_masses({int(T.mass_lab[s["ij"]]) for s in picker.chosen}):
        log(f"  {g['kind']} landmass {g['km2']:.1f} km^2 got no town: island land (ship-served sites)")
    towns, names = make_towns(T, picker.chosen, rng)
    log(f"towns: {n_geo} at geographic sites + {len(towns) - n_geo} "
        + ("extra villages (target)" if tgt else "upland villages (valley heads, shelves; >= 2.5 km from towns)"
           if T.theme == "islands" else "small towns on land still free (gap fill)")
        + f"; {nn_stats(towns)}  [{time.time() - T0:.1f} s]")
    home = specialise(T, R, towns) if interact else None
    if mode == "demand":
        need_count = (balance_needs(towns, economy, demand_affinity(T, home)) if balanced
                      else demand_needs(T, towns, rng, economy, home))
        counts, chains = demand_counts(need_count, economy)
        for k in T.off:
            counts[k] = 0
        for k in args.count:
            counts[k.split("=")[0]] = int(k.split("=")[1])
        log_demand(need_count, chains, counts)
        reserved = reserve_plateaus(T, counts, rng, towns)
    log(f"industries: {mode} set - " + ", ".join(f"{k} {v}" for k, v in counts.items() if v)
        + ("" if mode in ("all", "demand") else "; processors are left to the game's spawning"))
    P = place_industries(T, R, towns, counts, rng, reserved, future=mode not in ("all", "demand"),
                         fixed=mode == "demand", home=home)
    if mode == "demand":                 # nothing beyond the game's counts
        P.fill_cap = 0
    towns = make_room(T, picker, P, towns, counts)
    picker.report(n_towns)
    edges, res = picker.result()
    log(f"towns: {len(towns)}; {nn_stats(towns)}  [{time.time() - T0:.1f} s]")
    industries = industry_list(T, P, rng)
    cov0 = coverage(T, towns, industries)
    log(f"coverage before the fill: {fmt_cov(cov0)}\n  hill regions: {fmt_regions(region_cover(T, towns, industries))}"
        f"  [{time.time() - T0:.1f} s]")
    fill_coverage(T, P, towns)
    industries = industry_list(T, P, rng)
    cov = coverage(T, towns, industries)
    log(f"coverage after: {fmt_cov(cov)}\n  hill regions: {fmt_regions(region_cover(T, towns, industries))}"
        f"  [{time.time() - T0:.1f} s]")
    def supply(t, tag):
        land = [it["ij"] for it in industries if it["tag"] == tag and not INDUSTRIES[tag]["water"]]
        water = [it["ij"] for it in industries if it["tag"] == tag and INDUSTRIES[tag]["water"]]
        return float(R.chain_field(land, water)[1][t["ij"]])
    have = set(count_by_tag(industries))

    def supply_or_inputs(t, tag):
        if tag in have:
            return supply(t, tag)
        return max((supply(t, k) for g in INDUSTRIES[tag]["needs"] for k in g if k in have),  # inputs of a future
                   default=float("inf"))                                                    # plant
    if mode != "demand" and balanced:
        spawnable = None if mode == "all" else (lambda tag: can_spawn(tag, have))
        need_count = balance_needs(towns, economy, supply_affinity(supply_or_inputs),
                                   lambda c: TOWN_CARGOS[c][2] in have or (spawnable is not None
                                                                            and spawnable(TOWN_CARGOS[c][2])))
    elif mode != "demand":
        need_count = town_needs(towns, have, rng, economy, supply_or_inputs,
                                None if mode == "all" else (lambda tag: can_spawn(tag, have)), mode == "all")
    else:
        need_count = reassign_needs(towns, have, economy, supply, balanced)
    if interact:                         # every region in a chain with another one
        if link_regions(T, R, P, towns, industries, economy, supply, balanced):
            industries = industry_list(T, P, rng)
            cov = coverage(T, towns, industries)
        need_count = {}
        for t in towns:
            for c in t["needs"].values():
                need_count[c] = need_count.get(c, 0) + 1
    waiting = sorted({TOWN_CARGOS[c][2] for t in towns for c in t["needs"].values() if TOWN_CARGOS[c][2] not in have})
    log("town needs at the start (game: 1 commercial + 1 industrial each, tier 0"
        + (", balanced across the towns" if balanced else ", tier 1 allowed for cities" if mode == "all" else "")
        + "): "
        + ", ".join(f"{c} x{n}" for c, n in sorted(need_count.items()))
        + (f"; these wait for the game to spawn the plant: {', '.join(waiting)}" if waiting else ""))

    log_towns(T, towns)
    log_names(industries)
    log_mst(towns, edges, res)
    log_masses(T, towns, res, edges)
    if T.islets:
        on = [any(isl["mask"][it["ij"]] for it in industries if not INDUSTRIES[it["tag"]]["water"])
              for isl in T.islets]
        served = [islet_served(T, isl, industries) for isl in T.islets]
        log(f"islands >= {ISLET_SITE_KM2} km^2 without a town: {sum(on)}/{len(on)} with an industry on it, "
            f"{sum(served)}/{len(served)} with one on it or water industries within 1.5 km"
            + "".join(f"\n  nothing on it: {isl['km2']:.2f} km^2 at {T.xy(*isl['centre'])}"
                      for isl, o in zip(T.islets, on) if not o))
    links = chain_links(T, R, towns, industries)
    log_links(links)
    cross = log_interaction(T, R, towns, industries, links) if interact else ()

    lua = f"{out}_towns_industries.lua"
    with open(lua, "w", newline="") as f:
        f.write(lua_text(industries, towns))
    png = f"{out}_placement.png"
    n_sea = sum(bool(r.get("sea")) for r in res)
    title = (f"{Path(args.map).name}  seed {args.seed}, {mode} industries: {len(towns)} towns, {len(industries)} "
             f"industries; street MST "
             f"{sum(r['ok'] for r in res)}/{len(res) - n_sea} {'road ' if n_sea else ''}edges pass"
             + (f" + {n_sea} sea link{'s' if n_sea > 1 else ''}" if n_sea else "")
             + f"; {cov['share'] * 100:.0f}% of land within {COVER_R / 1000:.1f} km of a town or industry")
    if interact:
        n_linked = len({r["id"] for _, a, b in cross for r in (a, b) if r["worth"]})
        title += f"; {n_linked}/{sum(r['worth'] for r in T.reg)} regions in cross-region chains"
    render(T, towns, industries, png, title, edges, res, links, cov, sites if args.debug else (), cross=cross)

    rows, errors, warns = validate(T, towns, industries, res, P.approach, spawn_ok=mode not in ("all", "demand"),
                                   edges=edges, economy=economy)
    summary(rows, towns, industries)
    n_want = sum(v for v in counts.values())
    log(f"\nplaced {len(towns)}/{n_towns} towns, {len(industries)} industries ({n_want} wanted + "
        f"{len(industries) - n_want + sum(n for _, n, _ in P.unplaced)} coverage fill)")
    for tag, n, why in P.unplaced:
        log(f"  not placed: {tag} x{n} - {why}")
    for w in warns:
        log(f"  warning: {w}")
    log(f"written: {lua}, {png}  [{time.time() - T0:.1f} s, {R.calls} route searches]")
    if errors:
        log("VALIDATION FAILED:\n  " + "\n  ".join(errors))
        sys.exit(1)
    log("validation OK: every site passes its 4 m check (water industries on open water with their "
        "clearance, land ones on dry, road-connected land with their slope rules), spacing kept, every "
        "street MST edge buildable" + (" (sea links apart; each landmass's towns connected)" if n_sea else "")
        + ", every input chain and town need supplied")


if __name__ == "__main__":
    main()
