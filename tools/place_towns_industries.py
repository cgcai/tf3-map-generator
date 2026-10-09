#!/usr/bin/env python3
"""
place_towns_industries.py - terrain-aware towns and industries for a
generated TF3 map, written as a Map Editor "towns_industries" import file
(the same Lua format as the editor's own export). Replaces the game's
random, even distribution with placement that follows the terrain.

Usage
  python tools/place_towns_industries.py --map out/final/tf3_tropical_s3
         [--towns 20] [--seed 1] [--out PREFIX] [--count farm=4 steel_mill=1 ...]

Inputs   MAP_heightmap.png (16-bit, any 4k+1 size) and MAP_settings.json
         (import Min/Max; optional deep_harbours_xy_m, kept free of industries)
Outputs  PREFIX_towns_industries.lua  (default PREFIX = MAP)
         PREFIX_placement.png         shaded map with towns and industries

Coordinates: x = col*4 - half, y = half - row*4, half = (N-1)*4/2, metres
from the map centre, +y = north (top of the image). Water is h < 0 m.

Terrain analysis runs on a 16 m grid: slope (mean 4 m slope per cell), sea
vs river water (opening by width), distances to sea, river, river mouths,
deep harbours, water, land and big flats, flat/rough/dry share and mean
slope over footprint disks, local relief, relative sea depth (rank), the
road-connected mainland (water gaps up to 250 m can be bridged) and
plateau tops (flat ground clearly above the surrounding lowland, with a
way down). Each industry type has a terrain rule (paddy, pasture, hill
forest, hill pad, processing plant, ...) with relax levels 0-3 for hilly
or shallow-coast maps; its score is weighted by distance to its input
industries, to towns, and by smooth seeded noise. Placement is greedy with
hard spacing, and every pick must pass the same 4 m site check that the
final validation runs, so selection and validation agree.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage, signal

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
#   count    default number placed (27 in total: complete chains for every
#            tier-0 town cargo plus books, beverages, clothes, furniture, tools)
#   needs    groups of input industries, one of each group must be placed
#            first; the site is drawn towards them. near: extra attraction
#   town     near (~1.5 km), big (near the larger towns), any, far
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
    "coal_mine": ind("hill_pad", 0, town="far", inland=1.0, plateau=True, label="coal mine",
                     colour=(25, 25, 25)),
    "iron_ore_mine": ind("hill_pad", 0, town="far", inland=1.0, plateau=True, label="iron mine",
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
    "steel_mill": ind("processing", 0, needs=[("iron_ore_mine",), ("coal_mine",)], town="far",
                      label="steel mill", colour=(110, 110, 130)),
    "food_factory": ind("processing", 0, needs=[("fishing_grounds", "livestock_farm"), ("steel_mill",)],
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

# Town cargo demands (game: cargo categories with land uses and tiers):
# cargo -> (land use, tier, producing industry). A new (level 0) town asks
# for tier 0-1 cargo; one commercial and one industrial need per town.
TOWN_CARGOS = {
    "vegetables": ("com", 0, "farm"), "fish": ("com", 0, "fishing_grounds"), "meat": ("com", 0, "livestock_farm"),
    "beverages": ("com", 1, "brewery"), "books": ("com", 1, "printing_press"),
    "clothes": ("com", 1, "textile_factory"), "tinned_food": ("com", 1, "food_factory"),
    "planks": ("ind", 0, "saw_mill"), "fuel": ("ind", 0, "oil_refinery"), "bricks": ("ind", 0, "bricks_works"),
    "cement": ("ind", 0, "cement_plant"), "furniture": ("ind", 1, "furniture_factory"),
    "machines": ("ind", 1, "machine_factory"), "tools": ("ind", 1, "tool_factory"),
    "vehicles": ("ind", 2, "vehicle_factory"),
}
MAX_TIER = 1

# South China (eastern Guangdong / southern Fujian) place names; the largest
# towns take the first MAJOR names, the rest are drawn at random.
MAJOR = ["Shantou", "Chaozhou", "Jieyang", "Shanwei", "Puning"]
NAMES = ["Haifeng", "Lufeng", "Huilai", "Raoping", "Chenghai", "Nan'ao", "Zhangpu", "Yunxiao",
         "Dongshan", "Zhao'an", "Longhai", "Jinjiang", "Shishi", "Hui'an", "Xiapu", "Fuding", "Taishan",
         "Kaiping", "Enping", "Yangjiang", "Dianbai", "Wuchuan", "Lianjiang", "Chao'an", "Jiexi",
         "Chaoyang", "Haimen", "Gurao", "Dahao", "Huanggang", "Jiazi", "Shenquan", "Jinghai", "Liusha",
         "Fengshun", "Pinghe", "Hua'an", "Changtai", "Tong'an", "Nan'an", "Anxi", "Xianyou", "Fuqing",
         "Changle", "Sanrao", "Anbu", "Jinzao", "Queshi", "Mianhu", "Shaxi", "Xiashan", "Guanbu"]

TOWN = dict(r_fp=500.0,        # town footprint radius (m); 4 m check within it:
            rough=0.30,        # ... at most this share rough (dry, slope >= flat_s)
            flat_s=0.04,
            dry=0.55,          # ... at least this share dry (coastal towns ok)
            slope=0.05,        # ... mean slope of the dry part below this
            spacing=2000.0,    # minimum distance between town centres (m)
            repel=4500.0,      # soft repulsion range, spreads towns over the map
            h_max=150.0,       # no towns above this (m; relaxed on hilly maps)
            shore=120.0,       # town centre at least this far from water (m)
            edge=1000.0,       # ... and from the map edge (m)
            density=0.2)       # game maximum, towns per km^2 of land
# Plateau tops and upland plains: flat (slope < 5 %) ground rising rise m
# above the lowest ground within r_low, not a floor among high mountains
# (at most `above` m of higher ground within 500 m), at least `area` km^2,
# steep ground along >= `rim` of its edge (an escarpment), and a climbable
# (slope < climb) way down to the lowland. One industry per top, at most
# max_sites, for the types with plateau=True (hill_pad types first). The
# generated maps' upland plains sit 40-50 m above the coastal plain.
PLATEAU = dict(max_sites=3, rise=(40.0, 400.0), r_low=2500.0, above=120.0, area=0.15, climb=0.20,
               rim=0.15)
IND_GAP = 800.0                # industries keep this from each other and from towns (m)
EDGE_GAP = 700.0               # land industries keep this from the map edge (m)
HARBOUR_GAP = 700.0            # water industries keep this from natural deep harbours (m)
BRIDGE = 250.0                 # longest bridge a town road can build (m)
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
         "plateau": (200, 0.0, 0.07, 0.95, None)}
HILL_RULES = ("hill_forest", "plantation", "hill_pad")
FIELD_RULES = ("paddy", "lowland_field", "pasture")


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------
# terrain analysis on the 16 m grid

class Terrain:
    def __init__(self, prefix):
        with open(prefix + "_settings.json") as f:
            settings = json.load(f)
        s = settings["import_settings"]
        v = np.asarray(Image.open(prefix + "_heightmap.png"))
        lo, hi = float(s["Minimum Height"]), float(s["Maximum Height"])
        self.hf = (lo + v.astype(np.float32) * np.float32((hi - lo) / 65535.0))
        n = self.hf.shape[0]
        assert self.hf.shape == (n, n) and (n - 1) % C == 0, "square 4k+1 heightmap expected"
        self.n, self.half = n, (n - 1) * PX_FINE / 2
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
        edt = lambda m: ndimage.distance_transform_edt(~m) * DX if m.any() else np.full(m.shape, 1e9)
        self.d_sea, self.d_river, self.d_water = edt(self.sea), edt(self.river), edt(wet)
        self.d_land = edt(~wet)                                      # for water cells: to the shore
        self.d_mouth = edt(self.river & ndimage.binary_dilation(self.sea, iterations=2))
        self.harbours = [self.cell(x, y) for x, y in settings.get("deep_harbours_xy_m", [])]
        self.d_harbour = dist_to(self.harbours, wet.shape)
        i = np.arange(nc)
        e = np.minimum(i, nc - 1 - i) * DX
        self.d_edge = np.minimum(e[:, None], e[None, :])
        w = 2 * int(500 / DX) + 1
        self.relief = ndimage.maximum_filter(self.h, w) - ndimage.minimum_filter(self.h, w)
        # road-connected mainland: land plus water a bridge can span
        lab, nl = ndimage.label(~wet | (self.d_land <= BRIDGE / 2))
        cnt = np.bincount(lab.ravel(), weights=(~wet).ravel())
        cnt[0] = 0
        self.main = ~wet & (lab == np.argmax(cnt))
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
        gy, gx = np.gradient(ndimage.gaussian_filter(self.h, 200 / DX), DX)
        self.gx, self.gy = gx, -gy                                   # east, north
        gy, gx = np.gradient(ndimage.gaussian_filter(np.minimum(self.d_sea, 3000), 100 / DX), DX)
        self.cx, self.cy = gx, -gy
        self._disk = {}
        self.fields = {"slope": self.slope, "land": self.land.astype(np.float32),
                       "dry_slope": np.where(self.land, self.slope, 0).astype(np.float32),
                       "flat3": (self.land & (self.slope < 0.03)).astype(np.float32),
                       "flat4": (self.land & (self.slope < 0.04)).astype(np.float32),
                       "rough4": (self.land & (self.slope >= 0.04)).astype(np.float32),
                       "steep20": (self.slope > 0.20).astype(np.float32),
                       "steep25": (self.slope > 0.25).astype(np.float32)}
        self._plateaus()

    def _plateaus(self):
        """Plateau tops: see PLATEAU. Sets rise (m above the lowest ground
        within r_low), plateau mask and plateau_id (component label)."""
        P, nc = PLATEAU, self.nc
        hs = ndimage.gaussian_filter(self.h, 2)
        f = 4                                                        # on a 64 m grid for speed
        low = ndimage.minimum_filter(hs[::f, ::f], size=2 * int(P["r_low"] / (DX * f)) + 1)
        low = np.repeat(np.repeat(low, f, 0), f, 1)[:nc, :nc]
        self.rise = self.h - np.maximum(low, 0.0)
        higher = ndimage.maximum_filter(hs, 2 * int(500 / DX) + 1) - hs
        top = (self.land & (self.slope < 0.05) & (self.rise >= P["rise"][0]) & (self.rise <= P["rise"][1])
               & (higher <= P["above"]))
        lab, nl = ndimage.label(top)
        self.plateau = np.zeros_like(top)
        self.plateau_id = np.zeros(top.shape, int)
        if not nl:
            return
        area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        # escarpment: share of rim cells with steep ground within 160 m
        rim = top & ~ndimage.binary_erosion(top)
        steep = self.disk("steep20", 160) > 0.15
        n_rim = np.bincount(lab[rim], minlength=nl + 1)
        esc = np.bincount(lab[rim], weights=steep[rim], minlength=nl + 1) / np.maximum(n_rim, 1)
        # a way down: climbable ground connects the top with lowland
        cl, _ = ndimage.label(self.land & (self.slope < P["climb"]))
        lowland = self.land & (self.rise < 20) & (self.slope < 0.04)
        reach_l = np.unique(cl[lowland])
        reach = np.isin(cl, reach_l[reach_l > 0])
        ok = (area >= P["area"]) & (esc >= P["rim"])
        ok[0] = False
        self.plateau = top & ok[lab] & reach
        self.plateau_id = np.where(self.plateau, lab, 0)

    def disk(self, name, r_m):
        """Mean of a field over a disk of radius r_m (m), memoised."""
        key = (name, r_m)
        if key not in self._disk:
            r = max(1, int(round(r_m / DX)))
            y, x = np.ogrid[-r:r + 1, -r:r + 1]
            k = (x * x + y * y <= r * r).astype(np.float32)
            a = self.fields[name].astype(np.float32)
            num = signal.fftconvolve(a, k, mode="same")
            den = signal.fftconvolve(np.ones_like(a), k, mode="same")
            self._disk[key] = num / den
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


def site_check(T, x, y, kind, site=""):
    """The 4 m check shared by selection and validation. kind = "town" or an
    industry tag; site = "plateau" for a plateau site. Returns (stats, problems)."""
    if kind == "town":
        st = T.stats(x, y, TOWN["r_fp"])
        bad = []
        if st["h"] <= 0.5:
            bad.append(f"not on dry land (h {st['h']:.2f})")
        if st["rough"] > TOWN["rough"] or st["dry"] < TOWN["dry"] or st["slope"] >= TOWN["slope"]:
            bad.append(f"footprint rough {st['rough']:.2f}, dry {st['dry']:.2f}, slope {st['slope']:.3f}")
        if not st["main"]:
            bad.append("not road-connected to the mainland")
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
    if not st["main"]:
        bad.append("not road-connected to the mainland")
    return st, bad


def smooth_noise(shape, rng, sigma_m):
    z = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma_m / DX)
    return z / (z.std() + 1e-9)


def dist_to(points, shape):
    """Distance (m) from every cell to the nearest of points [(i, j), ...]."""
    if not points:
        return np.full(shape, 1e9)
    m = np.ones(shape, bool)
    for i, j in points:
        m[i, j] = False
    return ndimage.distance_transform_edt(m) * DX


def window(shape, i, j, r):
    i0, i1, j0, j1 = max(0, i - r), min(shape[0], i + r + 1), max(0, j - r), min(shape[1], j + r + 1)
    yy, xx = np.ogrid[i0 - i:i1 - i, j0 - j:j1 - j]
    return np.s_[i0:i1, j0:j1], (yy * yy + xx * xx) * DX * DX


def block(score, i, j, r_m):
    sl, d2 = window(score.shape, i, j, int(math.ceil(r_m / DX)))
    score[sl][d2 <= r_m * r_m] = -np.inf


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


def contour_angle(gx, gy, rng, eps=0.004):
    """Angle in (-pi/2, pi/2] of the contour through a point (long side
    along the contour), random where the ground is level."""
    if math.hypot(gx, gy) < eps:
        return float(rng.uniform(-math.pi / 2, math.pi / 2))
    a = math.atan2(gy, gx) + math.pi / 2
    return (a + math.pi / 2) % math.pi - math.pi / 2


def gauss(x, mu, sd):
    return np.exp(-((x - mu) / sd) ** 2)


# --------------------------------------------------------------------------
# towns

def place_towns(T, n, rng, avoid=()):
    """Greedy town sites; `avoid` = industry cells reserved beforehand (towns
    keep 1.2 km from them, the gap of a 'far' industry)."""
    rough = T.disk("rough4", TOWN["r_fp"])
    dry = T.disk("land", TOWN["r_fp"])
    ms = T.dry_slope(TOWN["r_fp"])
    plain = T.disk("flat4", 2000)                    # openness of the plain or valley
    acc_sea = np.exp(-np.maximum(T.d_sea - 300, 0) / 1500)
    acc_riv = np.exp(-np.maximum(T.d_river - 150, 0) / 800)
    acc = np.maximum(acc_sea, acc_riv)
    noise = smooth_noise(T.h.shape, rng, 600)
    base = ((1 - rough) ** 2 * dry * (0.3 + plain) * (0.55 + 0.45 * acc) * np.exp(-T.h / 150)
            * np.clip(1 + 0.2 * noise, 0.5, 1.5))
    accept = lambda i, j: not site_check(T, *T.xy(i, j), "town")[1]
    pts = []
    # relax: spacing first, then height and edge limits
    for lv, f in ((0, 1.0), (0, 0.8), (1, 0.8), (1, 0.65), (2, 0.5)):
        if len(pts) >= n:
            break
        h_max, edge, shore = ((TOWN["h_max"], TOWN["edge"], TOWN["shore"]),
                              (TOWN["h_max"] + 100, 0.8 * TOWN["edge"], TOWN["shore"]),
                              (TOWN["h_max"] + 250, 0.6 * TOWN["edge"], 0.7 * TOWN["shore"]))[lv]
        ok = (T.land & T.main & (T.slope < TOWN["flat_s"]) & (rough <= TOWN["rough"]) & (dry >= TOWN["dry"])
              & (ms < TOWN["slope"]) & (T.d_water >= shore) & (T.h < h_max) & (T.d_edge >= edge))
        score = np.where(ok, base, -np.inf)
        for p in avoid:
            block(score, *p, 1200.0 + 250 * 2.2)     # room for the 'far' gap of a big town
        for p in pts:
            sl, d2 = window(score.shape, *p, int(math.ceil(2 * TOWN["repel"] / DX)))
            score[sl] *= 1.0 - 0.6 * np.exp(-d2 / TOWN["repel"] ** 2)
            block(score, *p, TOWN["spacing"] * f)
        new, fails = pick(score, n - len(pts), TOWN["spacing"] * f, accept, TOWN["repel"])
        pts += new
        if (lv, f) != (0, 1.0) and new:
            log(f"  towns: {len(new)} placed with spacing {TOWN['spacing'] * f:.0f} m, height < {h_max:.0f} m")
    if len(pts) < n:
        log(f"  towns: only {len(pts)}/{n} placed - not enough flat, dry, connected land "
            f"(footprint {TOWN['r_fp']:.0f} m, <= {TOWN['rough'] * 100:.0f}% rough) even at 1 km spacing")
    # size: rank by the flat land around the town and water access, mapped
    # onto the game's spread (a couple of ~3 cities, many ~0.6-1.3 towns)
    cap = T.disk("flat4", 1500)
    raw = np.array([cap[p] * (0.75 + 0.25 * acc[p]) + 0.1 * plain[p] for p in pts])
    rank = np.empty(len(pts))
    rank[np.argsort(-raw)] = np.arange(len(pts)) / max(1, len(pts) - 1)
    towns = []
    for (i, j), q in zip(pts, rank):
        base_s = 0.65 + 2.45 * (1 - q) ** 2.6
        sf = np.clip(base_s * np.exp(rng.normal(0, 0.12, 3)), 0.6, 3.2)
        x, y = T.xy(i, j)
        towns.append(dict(ij=(i, j), x=x, y=y, size=[round(float(v), 2) for v in sf],
                          coastal=bool(T.d_sea[i, j] < 2000)))
    pool = list(dict.fromkeys(NAMES))
    rng.shuffle(pool)
    major = list(MAJOR)
    for k, t in enumerate(sorted(towns, key=lambda t: -sum(t["size"]))):
        if sum(t["size"]) / 3 >= 1.8 and major:
            t["name"] = major.pop(0)
        else:
            t["name"] = pool.pop() if pool else major.pop(0) if major else f"Xincun {k}"
    return towns


def town_needs(towns, placed_tags, rng):
    """One commercial and one industrial cargo per town, from the chains on
    the map (tier <= MAX_TIER); balanced, coastal towns lean to fish, inland
    ones to vegetables, tier-1 goods a little less common."""
    count = {}
    for t in towns:
        t["needs"] = {}
        for cat in ("com", "ind"):
            opts = sorted(c for c, (k, tier, src) in TOWN_CARGOS.items()
                          if k == cat and tier <= MAX_TIER and src in placed_tags)
            if not opts:
                continue
            w = []
            for c in opts:
                p = 1.0 if TOWN_CARGOS[c][1] == 0 else 0.6
                if c == "fish":
                    p *= 1.6 if t["coastal"] else 0.6
                elif c == "vegetables":
                    p *= 0.7 if t["coastal"] else 1.4
                w.append(p / (1 + count.get(c, 0)) ** 2)
            w = np.array(w) / sum(w)
            c = opts[int(rng.choice(len(opts), p=w))]
            count[c] = count.get(c, 0) + 1
            t["needs"][cat] = c
    return count


# --------------------------------------------------------------------------
# industry rules: terrain score (> 0 where the site is allowed) at relax
# level lv (0 = ideal, 3 = loosest). Town, input and noise weights are
# applied on top in place_industries; the 4 m CHECK always applies.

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
    valley; `inland` prefers the interior (coal, iron)."""
    rel, pmax, top, d_flat = ((100, 0.08, 0.5, 1200), (60, 0.09, 0.7, 2500), (30, 0.095, 0.85, 5000),
                              (0, 0.095, 1.0, 1e9))[lv]
    pad = T.dry_slope(150)
    h_top = min(350.0 if lv == 0 else 1e9, top * float(T.h.max()))
    ok = (T.land & (T.slope < 0.1) & (pad <= pmax) & (T.relief >= rel) & (T.h >= 10) & (T.h <= h_top)
          & (T.d_bigflat <= d_flat) & (T.disk("land", 150) >= 0.92))
    inland = spec.get("inland", 0.0)
    s = (np.clip(T.relief / 300, 0.05, 1) * (1.2 - pad / 0.1) * np.exp(-T.d_bigflat / 1500)
         * ((1 - inland) + inland * np.clip(T.d_sea / 8000, 0.1, 1)))
    return np.where(ok, s, -np.inf)


def rule_coastal_plant(T, spec, lv):
    """Refinery: flat, low land with ship access - the open coast, the
    natural deep harbour or a river mouth; then anywhere near water."""
    access = np.minimum(np.minimum(T.d_sea, T.d_harbour), T.d_mouth)
    fmin, h_max, d_max, rel = ((0.85, 15, 1000, 80), (0.8, 30, 1500, 150), (0.75, 60, 2500, 1e9),
                               (0.7, 100, 4000, 1e9))[lv]
    f = T.disk("flat3" if lv == 0 else "flat4", 300)
    d_acc = T.d_sea if lv == 0 else access if lv < 3 else np.minimum(access, T.d_water)
    ok = (T.land & (T.slope < 0.04) & (f >= fmin) & (T.disk("land", 300) >= 0.87) & (T.h < h_max)
          & (d_acc <= d_max) & (T.relief < rel))
    s = f * np.exp(-d_acc / 800) * np.exp(-T.h / 40)
    return np.where(ok, s, -np.inf)


def rule_processing(T, spec, lv):
    """Factories: flat land on a transport corridor (coast, river, open
    valley); `wet` draws it to water (paper mill)."""
    fmin, h_max, rel = ((0.85, 120, 200), (0.8, 250, 350), (0.75, 1e9, 1e9), (0.7, 1e9, 1e9))[lv]
    f = T.disk("flat4", 250)
    ok = (T.land & (T.slope < 0.05) & (f >= fmin) & (T.disk("land", 250) >= 0.92) & (T.h < h_max)
          & (T.relief < rel))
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


def rule_plateau(T, spec, lv):
    """Plateau top: flat footprint, well above the lowland, reachable."""
    f = T.disk("flat4", 200)
    ok = T.plateau & (f >= 0.85) & (T.disk("land", 200) >= 0.97)
    s = f * gauss(T.rise, 150, 150) * (0.5 + T.disk("flat4", 600))
    return np.where(ok, s, -np.inf)


RULES = {k[5:]: v for k, v in globals().items() if k.startswith("rule_")}


def town_factor(mode, ctx):
    d = ctx["d_town"]
    if mode == "near":
        return 0.3 + gauss(d, 1500, 1500)
    if mode == "far":
        return np.clip((d - 800) / 3000, 0.15, 1)
    if mode == "big":
        return 0.2 + ctx["big_town"]
    return 1.0


def reserve_plateaus(T, counts, rng):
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


def place_industries(T, towns, counts, rng, reserved=None):
    """Returns (industries, unplaced) where unplaced = [(tag, n_missing, reason)];
    reserved = pre-placed plateau sites."""
    # placement order: each type once its inputs are placed; among those, the
    # scarcest sites first (fewest ideal-terrain cells per industry wanted),
    # so plentiful types do not take the few spots a refinery can use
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
    placed = {k: [] for k in INDUSTRIES}     # tag -> [(i, j, level, site)]
    big = np.zeros(T.h.shape)
    ii, jj = np.ogrid[:T.nc, :T.nc]
    for t in towns:
        d = np.hypot(ii - t["ij"][0], jj - t["ij"][1]) * DX
        big = np.maximum(big, sum(t["size"]) / 9 * gauss(d, 1200, 1000))
    ctx = {"d_town": dist_to([t["ij"] for t in towns], T.h.shape), "big_town": big}
    unplaced = []

    def excluded(score, tag, own_spacing, lv=0):
        """Hard limits: mainland, shore and edge gaps, towns, other industries."""
        spec = INDUSTRIES[tag]
        if not spec["water"]:
            score[~T.main | (T.d_water < 60) | (T.d_edge < EDGE_GAP)] = -np.inf
        score[T.d_edge < 400] = -np.inf
        gap_t = 1200.0 if spec["town"] == "far" and lv < 2 else 0.0
        for t in towns:                      # bigger towns grow further
            block(score, *t["ij"], max(gap_t, IND_GAP + 250 * max(0.0, sum(t["size"]) / 3 - 1)))
        for k, pts in placed.items():
            for p in pts:
                block(score, *p[:2], own_spacing if k == tag else IND_GAP)
        return score

    for tag, pts in (reserved or {}).items():
        placed[tag] += pts

    for tag in order:
        spec, n = INDUSTRIES[tag], counts[tag]
        if n <= 0 or len(placed[tag]) >= n:
            continue
        missing = [g for g in spec["needs"] if not any(placed[t] for t in g)]
        if missing:
            why = " and ".join("/".join(g) for g in missing)
            unplaced.append((tag, n, f"needs {why}, which is not on the map"))
            log(f"  NOT PLACED {tag} x{n}: needs {why}, which is not on the map")
            continue
        linked = [t for g in spec["needs"] for t in g] + list(spec["near"])
        weight = town_factor(spec["town"], ctx) * np.clip(1 + 0.25 * smooth_noise(T.h.shape, rng, 800), 0.4, 1.6)
        for g in list(spec["needs"]) + [(t,) for t in spec["near"]]:
            pts = [p[:2] for t in g for p in placed[t]]
            if pts:
                weight = weight * (0.15 + np.exp(-dist_to(pts, T.h.shape) / 3000))
        others = [p[:2] for k, v in placed.items() if k not in linked for p in v]
        if others:                           # spread over the map, away from unrelated industries
            weight = weight * (1 - 0.5 * np.exp(-dist_to(others, T.h.shape) / 2500))
        acc = lambda i, j: not site_check(T, *T.xy(i, j), tag)[1]
        diag = []
        for lv in range(LEVELS):
            if len(placed[tag]) >= n:
                break
            f = (1.0, 0.8, 0.65, 0.5)[lv]
            terrain = RULES[spec["rule"]](T, spec, lv)
            score = excluded(terrain * weight, tag, spec["spacing"] * f, lv)
            new, fails = pick(score, n - len(placed[tag]), spec["spacing"] * f, acc)
            placed[tag] += [(i, j, lv, "") for i, j in new]
            diag.append((lv, np.isfinite(terrain).sum() * DX * DX / 1e4,
                         np.isfinite(score).sum() * DX * DX / 1e4, fails))
            if new and lv:
                log(f"  {tag}: {len(new)} placed at relax level {lv}")
        got = len(placed[tag])
        if got < n:
            lv, a_t, a_s, fails = diag[-1]
            why = (f"no site even at relax level {LEVELS - 1}: {a_t:.0f} ha fit the '{spec['rule']}' terrain rule, "
                   f"{a_s:.0f} ha left after the gaps to towns ({IND_GAP:.0f} m+) and industries"
                   + (", edge and harbour" if spec["water"] else ", mainland and edge")
                   + f", {fails} candidate cells failed the 4 m check")
            unplaced.append((tag, n - got, why))
            log(f"  NOT PLACED {tag} {got}/{n}: {why}")
    out = []
    for tag in INDUSTRIES:
        spec = INDUSTRIES[tag]
        for i, j, lv, site in placed[tag]:
            if spec["water"]:
                a = float(rng.uniform(-math.pi / 2, math.pi / 2))
            elif spec["rule"] == "coastal_plant":
                a = contour_angle(T.cx[i, j], T.cy[i, j], rng, 1e-4)   # along the coast
            else:
                a = contour_angle(T.gx[i, j], T.gy[i, j], rng)
            x, y = T.xy(i, j)
            out.append(dict(tag=tag, ij=(i, j), x=x, y=y, angle=a, level=lv, site=site))
    return out, unplaced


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


PLATEAU_RING = (255, 140, 0)


def render(T, towns, industries, path, title):
    """Shaded map under a header (title + legend); towns as white discs
    sized by their mean size factor with a ring for the footprint;
    industries as markers: square = fields, triangle = hills, circle =
    processing, diamond = water; an orange ring marks a plateau site."""
    step = max(1, math.ceil((T.n - 1) / 2048))           # preview <= ~2049 px
    mp = Image.fromarray(colorize(T.hf[::step, ::step], PX_FINE * step))
    f_town, f_ind, f_title = load_font(22, bold=True), load_font(16), load_font(24, bold=True)
    probe = ImageDraw.Draw(mp)
    rows = [("town (size, ring = 500 m footprint)", None)] + [
        (f"{INDUSTRIES[k]['label']} x{c}", k) for k, c in count_by_tag(industries).items()]
    if any(it["site"] == "plateau" for it in industries):
        rows.append(("plateau site", "plateau"))
    lines, x = [[]], 14
    for text, tag in rows:                   # wrap the legend
        w = 26 + probe.textlength(text, font=f_ind) + 26
        if x + w > mp.width - 14:
            lines.append([])
            x = 14
        lines[-1].append((x, text, tag))
        x += w
    top = 48 + 26 * len(lines)
    img = Image.new("RGB", (mp.width, mp.height + top), (20, 20, 20))
    img.paste(mp, (0, top))
    d = ImageDraw.Draw(img)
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

    for t in towns:
        x, y = px(t["x"], t["y"])
        r = TOWN["r_fp"] / (PX_FINE * step)
        d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255), width=2)
    marks = []
    for it in industries:
        x, y = px(it["x"], it["y"])
        if it["site"] == "plateau":
            d.ellipse([x - 17, y - 17, x + 17, y + 17], outline=PLATEAU_RING, width=4)
        draw_marker(d, x, y, marker_kind(it["tag"]), INDUSTRIES[it["tag"]]["colour"], 9)
        marks.append((x, y, 18 if it["site"] else 12, INDUSTRIES[it["tag"]]["label"], f_ind, 2))
    for t in towns:
        x, y = px(t["x"], t["y"])
        s = sum(t["size"]) / 3
        r = 6 + 4 * s
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255), outline=(0, 0, 0), width=3)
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
            elif tag == "plateau":
                d.ellipse([x, y - 9, x + 18, y + 9], outline=PLATEAU_RING, width=3)
            else:
                draw_marker(d, x + 8, y, marker_kind(tag), INDUSTRIES[tag]["colour"], 7)
            d.text((x + 26, y - 10), text, fill=(235, 235, 235), font=f_ind)
    img.save(path, optimize=True)


def count_by_tag(industries):
    c = {}
    for it in industries:
        c[it["tag"]] = c.get(it["tag"], 0) + 1
    return c


# --------------------------------------------------------------------------
# validation at 4 m: decode the written positions back onto the heightmap

def validate(T, towns, industries):
    rows, errors = [], []
    for t in towns:
        st, bad = site_check(T, t["x"], t["y"], "town")
        rows.append(dict(st, kind="town", level=0))
        errors += [f"town {t['name']} ({t['x']}, {t['y']}): {b}" for b in bad]
    for it in industries:
        st, bad = site_check(T, it["x"], it["y"], it["tag"], it["site"])
        kind = it["tag"] + (" plateau" if it["site"] == "plateau" else "")
        rows.append(dict(st, kind=kind, level=it["level"]))
        errors += [f"{kind} ({it['x']}, {it['y']}): {b}" for b in bad]
    # spacing and chains
    for a in range(len(towns)):
        for b in range(a + 1, len(towns)):
            dd = math.dist((towns[a]["x"], towns[a]["y"]), (towns[b]["x"], towns[b]["y"]))
            if dd < TOWN["spacing"] * 0.5 - 1:
                errors.append(f"towns {towns[a]['name']} and {towns[b]['name']} only {dd:.0f} m apart")
    for it in industries:
        for t in towns:
            dd = math.dist((it["x"], it["y"]), (t["x"], t["y"]))
            if dd < IND_GAP - DX:
                errors.append(f"{it['tag']} only {dd:.0f} m from {t['name']}")
        if INDUSTRIES[it["tag"]]["water"] and T.harbours:
            if float(T.d_harbour[T.cell(it["x"], it["y"])]) < HARBOUR_GAP - DX:
                errors.append(f"{it['tag']} ({it['x']}, {it['y']}) in the deep harbour basin")
    for a in range(len(industries)):
        for b in range(a + 1, len(industries)):
            A, B = industries[a], industries[b]
            if math.dist((A["x"], A["y"]), (B["x"], B["y"])) < IND_GAP - DX:
                errors.append(f"{A['tag']} and {B['tag']} closer than {IND_GAP:.0f} m")
    have = set(count_by_tag(industries))
    for tag in have:
        for g in INDUSTRIES[tag]["needs"]:
            if not have & set(g):
                errors.append(f"{tag} placed without any of {g}")
    for t in towns:
        for c in t["needs"].values():
            if TOWN_CARGOS[c][2] not in have:
                errors.append(f"town {t['name']} needs {c} but no {TOWN_CARGOS[c][2]} is placed")
    return rows, errors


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


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="map prefix, e.g. out/final/tf3_tropical_s3")
    ap.add_argument("--towns", type=int, default=20, help="number of towns (default 20)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="output prefix (default: the --map prefix)")
    ap.add_argument("--count", nargs="*", default=[], metavar="TAG=N",
                    help="industry counts, e.g. --count farm=4 iron_ore_mine=1 coal_mine=1 steel_mill=1; "
                         "tags: " + ", ".join(INDUSTRIES))
    args = ap.parse_args()
    counts = {k: v["count"] for k, v in INDUSTRIES.items()}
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
    land_km2 = (~T.wet).sum() * DX * DX / 1e6
    log(f"  {T.n} px = {(T.n - 1) * PX_FINE / 1000:.2f} km, {T.nc} cells @ {DX:.0f} m; land {land_km2:.0f} km^2, "
        f"sea {T.sea.mean() * 100:.0f}%, river water {T.river.sum() * DX * DX / 1e6:.2f} km^2, "
        f"flat land {T.flat.mean() * 100:.0f}%, deep harbours {len(T.harbours)}")
    if args.towns > TOWN["density"] * land_km2:
        log(f"  warning: {args.towns} towns exceed the game's {TOWN['density']}/km^2 of land")
    reserved = reserve_plateaus(T, counts, rng)
    towns = place_towns(T, args.towns, rng, [p[:2] for v in reserved.values() for p in v])
    log(f"towns: {len(towns)}")
    industries, unplaced = place_industries(T, towns, counts, rng, reserved)
    need_count = town_needs(towns, set(count_by_tag(industries)), rng)
    log("town needs: " + ", ".join(f"{c} x{n}" for c, n in sorted(need_count.items())))

    lua = f"{out}_towns_industries.lua"
    with open(lua, "w", newline="") as f:
        f.write(lua_text(industries, towns))
    png = f"{out}_placement.png"
    title = f"{Path(args.map).name}  seed {args.seed}: {len(towns)} towns, {len(industries)} industries"
    render(T, towns, industries, png, title)

    rows, errors = validate(T, towns, industries)
    summary(rows, towns, industries)
    n_want = sum(v for v in counts.values())
    log(f"\nplaced {len(towns)}/{args.towns} towns, {len(industries)}/{n_want} industries")
    for tag, n, why in unplaced:
        log(f"  not placed: {tag} x{n} - {why}")
    log(f"written: {lua}, {png}")
    if errors:
        log("VALIDATION FAILED:\n  " + "\n  ".join(errors))
        sys.exit(1)
    log("validation OK: every site passes its 4 m check (water industries on open water with their "
        "clearance, land ones on dry, road-connected land with their slope rules), spacing kept, every "
        "input chain and town need supplied")


if __name__ == "__main__":
    main()
