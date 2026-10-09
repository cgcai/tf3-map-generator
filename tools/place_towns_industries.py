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
Outputs  PREFIX_towns_industries.lua  (default PREFIX = MAP)
         PREFIX_placement.png         shaded map with towns and industries

Coordinates: x = col*4 - half, y = half - row*4, half = (N-1)*4/2, metres
from the map centre, +y = north (top of the image). Water is h < 0 m.

Terrain analysis runs on a 16 m grid: slope (mean 4 m slope per cell), sea
vs river water (opening by width), distances to sea, river, water, land and
big flats, flat/rough share and mean slope over footprint disks, local
relief, relative sea depth, and the road-connected mainland (water gaps up
to 250 m can be bridged). Each industry type has a terrain rule (an
archetype: paddy, pasture, hill forest, hill pad, processing plant, ...);
its score is then weighted by distance to its input industries, to towns,
and by smooth seeded noise. Placement is greedy with hard spacing.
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
#   wet / inland  rule options (draw to water / to the interior)
INDUSTRIES = {
    # raw, lowland and hills
    "farm": ind("paddy", 3, town="near", label="farm", colour=(250, 220, 60)),
    "cotton_farm": ind("lowland_field", 1, town="far", label="cotton", colour=(245, 245, 235)),
    "livestock_farm": ind("pasture", 1, needs=[("farm",)], label="livestock", colour=(240, 150, 70)),
    "rubber_farm": ind("plantation", 0, town="far", label="rubber", colour=(130, 210, 90)),
    "forest": ind("hill_forest", 2, town="far", spacing=4000.0, label="forest", colour=(20, 100, 35)),
    "quarry": ind("hill_pad", 1, town="far", label="quarry", colour=(175, 175, 175)),
    "clay_pit": ind("lowland_field", 1, town="near", wet=1.0, label="clay pit", colour=(200, 120, 80)),
    "sand_pit": ind("lowland_field", 0, town="far", wet=0.5, label="sand pit", colour=(230, 205, 150)),
    "oil_well": ind("hill_pad", 0, town="far", label="oil well", colour=(70, 70, 70)),
    "coal_mine": ind("hill_pad", 0, town="far", inland=1.0, label="coal mine", colour=(25, 25, 25)),
    "iron_ore_mine": ind("hill_pad", 0, town="far", inland=1.0, label="iron mine", colour=(175, 85, 60)),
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

TOWN = dict(r_fp=500.0,        # town footprint radius (m): within it at most
            rough=0.30,        # ... this share of rough land (slope >= flat_s)
            flat_s=0.04,
            dry=0.55,          # ... and at least this share dry (coastal towns ok)
            spacing=2000.0,    # minimum distance between town centres (m)
            repel=4500.0,      # soft repulsion range, spreads towns over the map
            h_max=150.0,       # no towns above this (m)
            shore=120.0,       # town centre at least this far from water (m)
            edge=1000.0,       # ... and from the map edge (m)
            density=0.2)       # game maximum, towns per km^2 of land
IND_GAP = 800.0                # industries keep this from each other and from towns (m)
BRIDGE = 250.0                 # longest bridge a town road can build (m)
DX = 16.0                      # analysis grid (m)
C = int(DX / PX_FINE)          # fine pixels per analysis cell
R_SEA = 80.0                   # water narrower than 2 * R_SEA is river (or a ria finger)
# validation per rule: footprint radius (m), mean slope range, optional core (radius, max slope)
CHECK = {"paddy": (250, 0.0, 0.04, None), "lowland_field": (250, 0.0, 0.05, None),
         "processing": (250, 0.0, 0.05, None), "coastal_plant": (300, 0.0, 0.04, None),
         "pasture": (200, 0.02, 0.14, None), "hill_forest": (400, 0.08, 0.7, (80, 0.2)),
         "plantation": (300, 0.03, 0.3, (80, 0.14)), "hill_pad": (150, 0.0, 0.10, None)}
HILL_RULES = ("hill_forest", "plantation", "hill_pad")
FIELD_RULES = ("paddy", "lowland_field", "pasture")


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------
# terrain analysis on the 16 m grid

class Terrain:
    def __init__(self, prefix):
        with open(prefix + "_settings.json") as f:
            s = json.load(f)["import_settings"]
        v = np.asarray(Image.open(prefix + "_heightmap.png"))
        lo, hi = float(s["Minimum Height"]), float(s["Maximum Height"])
        self.hf = (lo + v.astype(np.float32) * np.float32((hi - lo) / 65535.0))
        n = self.hf.shape[0]
        assert self.hf.shape == (n, n) and (n - 1) % C == 0, "square 4k+1 heightmap expected"
        self.n, self.half = n, (n - 1) * PX_FINE / 2
        gy, gx = np.gradient(self.hf, PX_FINE)
        self.s4 = np.hypot(gx, gy)
        del gy, gx
        sub = np.s_[::C, ::C]
        self.h = ndimage.uniform_filter(self.hf, C + 1)[sub]
        self.slope = ndimage.uniform_filter(self.s4, C + 1)[sub]     # mean 4 m slope per cell
        hmin = ndimage.minimum_filter(self.hf, C + 1)[sub]
        self.hmax = ndimage.maximum_filter(self.hf, C + 1)[sub]
        self.nc = self.h.shape[0]
        self.land = hmin > 0.5                                       # every 4 m pixel dry
        wet = self.h < 0
        self.wet = wet
        # sea = opening of the water by R_SEA, largest body; the rest is river
        core = ndimage.distance_transform_edt(wet) * DX > R_SEA
        lab, nl = ndimage.label(core)
        if nl:
            core = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        self.sea = wet & (ndimage.distance_transform_edt(~core) * DX <= R_SEA + DX)
        self.river = wet & ~self.sea
        big = 1e9
        edt = lambda m: ndimage.distance_transform_edt(~m) * DX if m.any() else np.full(m.shape, big)
        self.d_sea, self.d_river, self.d_water = edt(self.sea), edt(self.river), edt(wet)
        self.d_land = edt(~wet)                                      # for water cells: to the shore
        i = np.arange(self.nc)
        e = np.minimum(i, self.nc - 1 - i) * DX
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
        # relative depth of the open sea (rank 0..1 among cells >= 350 m offshore),
        # so platforms find the deepest water even on a shallow coast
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
                       "flat3": (self.land & (self.slope < 0.03)).astype(np.float32),
                       "flat4": (self.land & (self.slope < 0.04)).astype(np.float32),
                       "rough4": (~wet & (self.slope >= 0.04)).astype(np.float32),
                       "steep25": (self.slope > 0.25).astype(np.float32)}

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

    def xy(self, i, j):
        """Analysis cell -> TF3 position (m), on the 4 m grid."""
        return int(round(j * DX - self.half)), int(round(self.half - i * DX))

    def ij(self, x, y):
        """TF3 position -> fine pixel (row, col)."""
        return int(round((self.half - y) / PX_FINE)), int(round((x + self.half) / PX_FINE))

    def cell(self, x, y):
        i, j = self.ij(x, y)
        return min(self.nc - 1, round(i / C)), min(self.nc - 1, round(j / C))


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


def pick(score, n, spacing, repel=0.0):
    """Greedy: best cell, block `spacing` around it (and damp the score
    within `repel` metres), repeat. Spacing is relaxed if n do not fit."""
    for f in (1.0, 0.8, 0.65, 0.5):
        s, pts = score.copy(), []
        for _ in range(n):
            k = int(np.argmax(s))
            if not s.flat[k] > 0:
                break
            i, j = divmod(k, s.shape[1])
            pts.append((i, j))
            if repel:
                sl, d2 = window(s.shape, i, j, int(math.ceil(2 * repel / DX)))
                s[sl] *= 1.0 - 0.6 * np.exp(-d2 / repel ** 2)
            block(s, i, j, spacing * f)
        if len(pts) == n:
            break
    if f < 1.0 or len(pts) < n:
        log(f"    note: {len(pts)}/{n} placed, spacing relaxed to {spacing * f:.0f} m")
    return pts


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

def place_towns(T, n, rng):
    rough = T.disk("rough4", TOWN["r_fp"])
    dry = T.disk("land", TOWN["r_fp"])
    ms = T.disk("slope", 300)
    plain = T.disk("flat4", 2000)                    # openness of the plain or valley
    acc_sea = np.exp(-np.maximum(T.d_sea - 300, 0) / 1500)
    acc_riv = np.exp(-np.maximum(T.d_river - 150, 0) / 800)
    acc = np.maximum(acc_sea, acc_riv)
    ok = (T.land & T.main & (T.slope < TOWN["flat_s"]) & (rough <= TOWN["rough"]) & (dry >= TOWN["dry"])
          & (ms < 0.05) & (T.d_water >= TOWN["shore"]) & (T.h < TOWN["h_max"]) & (T.d_edge >= TOWN["edge"]))
    noise = smooth_noise(T.h.shape, rng, 600)
    score = ((1 - rough) ** 2 * dry * (0.3 + plain) * (0.55 + 0.45 * acc) * np.exp(-T.h / 150)
             * np.clip(1 + 0.2 * noise, 0.5, 1.5))
    score = np.where(ok, score, -np.inf)
    pts = pick(score, n, TOWN["spacing"], TOWN["repel"])
    # size: rank by the flat land around the town and water access, mapped
    # onto the game's spread (a couple of ~3 cities, many ~0.6-1.3 towns)
    cap = T.disk("flat4", 1500)
    raw = np.array([cap[p] * (0.75 + 0.25 * acc[p]) + 0.1 * plain[p] for p in pts])
    rank = np.empty(len(pts))
    rank[np.argsort(-raw)] = np.arange(len(pts)) / max(1, len(pts) - 1)
    towns = []
    for (i, j), q in zip(pts, rank):
        base = 0.65 + 2.45 * (1 - q) ** 2.6
        sf = np.clip(base * np.exp(rng.normal(0, 0.12, 3)), 0.6, 3.2)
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
# industry rules: terrain score (> 0 where the site is allowed). Town,
# input and noise weights are applied on top in place_industries.

def rule_paddy(T, spec):
    """Paddies: flat lowland and valley floors, best by a river."""
    f = T.disk("flat3", 250)
    ok = T.land & (T.slope < 0.03) & (f >= 0.9) & (T.h < 60) & (T.relief < 120)
    acc_riv = np.exp(-np.maximum(T.d_river - 150, 0) / 1000)
    return np.where(ok, f * np.exp(-T.h / 50) * (0.8 + 0.2 * acc_riv) * T.coastal, -np.inf)


def rule_lowland_field(T, spec):
    """Flat lowland (cotton, clay and sand pits); `wet` draws it to water."""
    f = T.disk("flat4", 250)
    ok = T.land & (T.slope < 0.04) & (f >= 0.85) & (T.h < 80) & (T.relief < 150)
    wet = spec.get("wet", 0.0)
    s = f * np.exp(-T.h / 80) * T.coastal * ((1 - wet) + wet * np.exp(-T.d_water / 600))
    return np.where(ok, s, -np.inf)


def rule_pasture(T, spec):
    """Gentle hills and valley margins (3-12 %), lowish, next to a flat."""
    ms = T.disk("slope", 200)
    ok = (T.land & (ms >= 0.03) & (ms <= 0.12) & (T.disk("steep25", 150) < 0.1) & (T.h < 120)
          & (T.d_bigflat < 600))
    return np.where(ok, gauss(ms, 0.07, 0.035) * np.exp(-T.h / 100) * T.coastal, -np.inf)


def rule_hill_forest(T, spec):
    """Wooded hillside (12-60 % around) with a reasonably flat core, not the
    highest peaks, within 1.5 km of a valley floor so it can be reached."""
    ms, core = T.disk("slope", 400), T.disk("slope", 80)
    h_top = min(600.0, 0.7 * float(T.h.max()))
    ok = (T.land & (ms >= 0.12) & (ms <= 0.6) & (core <= 0.15) & (T.h >= 30) & (T.h <= h_top)
          & (T.d_bigflat <= 1500))
    s = gauss(ms, 0.28, 0.15) * gauss(T.d_bigflat, 600, 700) * np.clip((T.h - 30) / 100, 0.1, 1)
    return np.where(ok, s, -np.inf)


def rule_plantation(T, spec):
    """Rubber on gentle-moderate low hills (5-25 %), flat core, reachable."""
    ms, core = T.disk("slope", 300), T.disk("slope", 80)
    ok = (T.land & (ms >= 0.05) & (ms <= 0.25) & (core <= 0.10) & (T.h >= 15) & (T.h <= 250)
          & (T.d_bigflat <= 1000))
    return np.where(ok, gauss(ms, 0.12, 0.07) * np.exp(-T.h / 200), -np.inf)


def rule_hill_pad(T, spec):
    """Mines, quarries, oil wells: a flat pad at the foot of real hills
    (>= 100 m relief within 500 m), not on the peaks, reachable from a
    valley; `inland` prefers the interior (coal, iron)."""
    pad = T.disk("slope", 150)
    h_top = min(350.0, 0.5 * float(T.h.max()))
    ok = (T.land & (T.slope < 0.08) & (pad <= 0.08) & (T.relief >= 100) & (T.h >= 20) & (T.h <= h_top)
          & (T.d_bigflat <= 1200))
    inland = spec.get("inland", 0.0)
    s = (np.clip(T.relief / 300, 0, 1) * (1.2 - pad / 0.08) * np.exp(-T.d_bigflat / 1500)
         * ((1 - inland) + inland * np.clip(T.d_sea / 8000, 0.1, 1)))
    return np.where(ok, s, -np.inf)


def rule_coastal_plant(T, spec):
    """Refinery: flat, low coastal land on the open sea (tanker access),
    away from mountains."""
    f = T.disk("flat3", 300)
    ok = (T.land & (T.slope < 0.03) & (f >= 0.85) & (T.h < 15) & (T.d_sea >= 100) & (T.d_sea <= 1000)
          & (T.relief < 80))
    return np.where(ok, f * np.exp(-T.d_sea / 500), -np.inf)


def rule_processing(T, spec):
    """Factories: flat land on a transport corridor (coast, river, open
    valley); `wet` draws it to water (paper mill)."""
    f = T.disk("flat4", 250)
    ok = T.land & (T.slope < 0.04) & (f >= 0.85) & (T.h < 120) & (T.relief < 200)
    corridor = np.maximum(np.maximum(np.exp(-np.maximum(T.d_sea - 300, 0) / 2000),
                                     np.exp(-np.maximum(T.d_river - 150, 0) / 1000)), T.disk("flat4", 2000))
    wet = spec.get("wet", 0.0)
    s = f * (0.4 + 0.6 * corridor) * np.exp(-T.h / 150) * ((1 - wet) + wet * np.exp(-T.d_water / 800))
    return np.where(ok, s, -np.inf)


def water_ok(T, spec, edge):
    return T.sea & (T.hmax < -2) & (T.d_land >= spec["clear"] + DX) & (T.d_edge >= edge)


def rule_offshore(T, spec):
    """Oil platform: the deepest open water (top half by depth)."""
    ok = water_ok(T, spec, 1200) & (T.depth_rank >= 0.5)
    return np.where(ok, T.depth_rank ** 3, -np.inf)


def rule_fishing(T, spec):
    """Fishing grounds: moderate depth in the sea and bays."""
    ok = water_ok(T, spec, 500) & (T.depth_rank >= 0.1) & (T.depth_rank <= 0.85)
    return np.where(ok, gauss(T.depth_rank, 0.45, 0.25) * (0.3 + T.disk("land", 1500)), -np.inf)


def rule_shallows(T, spec):
    """Sand dredger: shallow-moderate water, best off a river mouth."""
    ok = water_ok(T, spec, 500) & (T.depth_rank <= 0.6)
    return np.where(ok, gauss(T.depth_rank, 0.25, 0.2) * (0.2 + np.exp(-T.d_river / 1500)), -np.inf)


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


def place_industries(T, towns, counts, rng):
    # placement order: catalogue order, each type once its inputs are placed
    order, done = [], set()
    while len(order) < len(INDUSTRIES):
        k = next((k for k in INDUSTRIES if k not in done
                  and all(any(t in done for t in g) for g in INDUSTRIES[k]["needs"])), None)
        if k is None:
            order += [k for k in INDUSTRIES if k not in done]
            break
        order.append(k)
        done.add(k)
    placed = {k: [] for k in INDUSTRIES}
    big = np.zeros(T.h.shape)
    ii, jj = np.ogrid[:T.nc, :T.nc]
    for t in towns:
        d = np.hypot(ii - t["ij"][0], jj - t["ij"][1]) * DX
        big = np.maximum(big, sum(t["size"]) / 9 * gauss(d, 1200, 1000))
    ctx = {"d_town": dist_to([t["ij"] for t in towns], T.h.shape), "big_town": big}
    for tag in order:
        spec, n = INDUSTRIES[tag], counts[tag]
        if n <= 0:
            continue
        missing = [g for g in spec["needs"] if not any(placed[t] for t in g)]
        if missing:
            log(f"  {tag}: skipped, needs {' and '.join('/'.join(g) for g in missing)} on the map")
            continue
        score = RULES[spec["rule"]](T, spec).astype(np.float64)
        score *= town_factor(spec["town"], ctx)
        linked = [t for g in spec["needs"] for t in g] + list(spec["near"])
        for g in list(spec["needs"]) + [(t,) for t in spec["near"]]:
            pts = [p for t in g for p in placed[t]]
            if pts:
                score *= 0.15 + np.exp(-dist_to(pts, T.h.shape) / 3000)
        # spread over the map: damp the score near unrelated industries
        others = [p for k, v in placed.items() if k not in linked for p in v]
        if others:
            score *= 1 - 0.5 * np.exp(-dist_to(others, T.h.shape) / 2500)
        score *= np.clip(1 + 0.25 * smooth_noise(T.h.shape, rng, 800), 0.4, 1.6)
        if not spec["water"]:
            score[~T.main | (T.d_water < 60)] = -np.inf
        score[T.d_edge < 400] = -np.inf
        gap_t = 1200.0 if spec["town"] == "far" else 0.0
        for t in towns:                      # bigger towns grow further
            block(score, *t["ij"], max(gap_t, IND_GAP + 250 * max(0.0, sum(t["size"]) / 3 - 1)))
        for pts in placed.values():
            for p in pts:
                block(score, *p, IND_GAP)
        log(f"  {tag}: {int(np.isfinite(score).sum() * DX * DX / 1e4)} ha of candidate cells")
        placed[tag] = pick(score, n, spec["spacing"])
    out = []
    for tag in INDUSTRIES:
        spec = INDUSTRIES[tag]
        for i, j in placed[tag]:
            if spec["water"]:
                a = float(rng.uniform(-math.pi / 2, math.pi / 2))
            elif spec["rule"] == "coastal_plant":
                a = contour_angle(T.cx[i, j], T.cy[i, j], rng, 1e-4)   # along the coast
            else:
                a = contour_angle(T.gx[i, j], T.gy[i, j], rng)
            x, y = T.xy(i, j)
            out.append(dict(tag=tag, ij=(i, j), x=x, y=y, angle=a))
    return out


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


def render(T, towns, industries, path, title):
    """Shaded map under a header (title + legend); towns as white discs
    sized by their mean size factor with a ring for the footprint;
    industries as markers: square = fields, triangle = hills, circle =
    processing, diamond = water."""
    step = max(1, math.ceil((T.n - 1) / 2048))           # preview <= ~2049 px
    mp = Image.fromarray(colorize(T.hf[::step, ::step], PX_FINE * step))
    f_town, f_ind, f_title = load_font(22, bold=True), load_font(16), load_font(24, bold=True)
    probe = ImageDraw.Draw(mp)
    rows = [("town (size, ring = 500 m footprint)", None)] + [
        (f"{INDUSTRIES[k]['label']} x{c}", k) for k, c in count_by_tag(industries).items()]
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
        draw_marker(d, x, y, marker_kind(it["tag"]), INDUSTRIES[it["tag"]]["colour"], 9)
        marks.append((x, y, 12, INDUSTRIES[it["tag"]]["label"], f_ind, 2))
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
    hf = T.hf
    s16 = ndimage.uniform_filter(T.s4, C + 1)            # 16 m mean slope at 4 m spacing
    rows, errors = [], []

    def stats(x, y, r_m):
        i, j = T.ij(x, y)
        sl, d2 = window(hf.shape, i, j, int(r_m / PX_FINE))
        disk = d2 * (PX_FINE / DX) ** 2 <= r_m * r_m
        ss, hw = s16[sl][disk], hf[sl][disk]
        dry = hw > 0.5
        return dict(h=float(hf[i, j]), slope=float(ss[dry].mean()) if dry.any() else 0.0,
                    rough=float((dry & (ss >= 0.04)).mean()), wet=float((hw < 0).mean()),
                    dry=float(dry.mean()), d_sea=float(T.d_sea[T.cell(x, y)]))

    for t in towns:
        st = stats(t["x"], t["y"], TOWN["r_fp"])
        rows.append(dict(st, kind="town"))
        where = f"town {t['name']} ({t['x']}, {t['y']})"
        if st["h"] <= 0.5:
            errors.append(f"{where}: not on dry land (h {st['h']:.2f})")
        if not (st["rough"] <= TOWN["rough"] + 0.05 and st["dry"] >= TOWN["dry"] - 0.05 and st["slope"] < 0.05):
            errors.append(f"{where}: footprint rough {st['rough']:.2f}, dry {st['dry']:.2f}, slope {st['slope']:.3f}")
        if not T.main[T.cell(t["x"], t["y"])]:
            errors.append(f"{where}: not road-connected to the mainland")
    for it in industries:
        spec = INDUSTRIES[it["tag"]]
        where = f"{it['tag']} ({it['x']}, {it['y']})"
        if spec["water"]:
            st = stats(it["x"], it["y"], spec["clear"])
            rows.append(dict(st, kind=it["tag"]))
            if not (st["h"] < 0 and st["wet"] == 1.0):
                errors.append(f"{where}: h {st['h']:.1f}, only {st['wet'] * 100:.0f}% water within "
                              f"{spec['clear']:.0f} m")
            continue
        r, lo, hi, core = CHECK[spec["rule"]]
        st = stats(it["x"], it["y"], r)
        rows.append(dict(st, kind=it["tag"]))
        if st["h"] <= 0.5:
            errors.append(f"{where}: not on dry land (h {st['h']:.2f})")
        if not lo <= st["slope"] <= hi:
            errors.append(f"{where}: footprint slope {st['slope']:.3f} outside {lo:.2f}-{hi:.2f}")
        if spec["rule"] not in HILL_RULES + ("pasture",) and st["dry"] < 0.9:
            errors.append(f"{where}: footprint only {st['dry'] * 100:.0f}% dry")
        if core and stats(it["x"], it["y"], core[0])["slope"] > core[1]:
            errors.append(f"{where}: core steeper than {core[1]:.2f}")
        if not T.main[T.cell(it["x"], it["y"])]:
            errors.append(f"{where}: not road-connected to the mainland")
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
    log(f"\n{'type':<18}{'n':>3}  {'elev m min/mean/max':>21}  {'fp slope % mean/max':>20}"
        f"  {'rough':>5}  {'d sea km':>11}  {'d town km':>9}")
    tpos = np.array([(t["x"], t["y"]) for t in towns], float).reshape(-1, 2)
    for k in ["town"] + list(INDUSTRIES):
        R = [r for r in rows if r["kind"] == k]
        if not R:
            continue
        h = np.array([r["h"] for r in R])
        s = np.array([r["slope"] for r in R]) * 100
        ro = np.array([r["rough"] for r in R])
        ds = np.array([r["d_sea"] for r in R]) / 1000
        dt = "-"
        if k != "town" and len(tpos):
            pts = np.array([(it["x"], it["y"]) for it in industries if it["tag"] == k], float)
            dmin = np.sqrt(((pts[:, None] - tpos[None]) ** 2).sum(-1)).min(1) / 1000
            dt = f"{dmin.min():.1f}-{dmin.max():.1f}"
        log(f"{k:<18}{len(R):>3}  {h.min():>7.1f}/{h.mean():>6.1f}/{h.max():>6.1f}  "
            f"{s.mean():>13.1f}/{s.max():>5.1f}  {ro.mean():>5.2f}  {ds.min():>5.2f}-{ds.max():<5.2f}  {dt:>9}")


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
        f"flat land {T.flat.mean() * 100:.0f}%")
    if args.towns > TOWN["density"] * land_km2:
        log(f"  warning: {args.towns} towns exceed the game's {TOWN['density']}/km^2 of land")
    towns = place_towns(T, args.towns, rng)
    log(f"towns: {len(towns)}")
    industries = place_industries(T, towns, counts, rng)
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
    log(f"\nwritten: {lua}, {png}")
    if errors:
        log("VALIDATION FAILED:\n  " + "\n  ".join(errors))
        sys.exit(1)
    log("validation OK: water industries on open water with their clearance, land ones on dry, "
        "road-connected land with their slope rules met, spacing kept, every input chain and town need "
        "supplied")


if __name__ == "__main__":
    main()
