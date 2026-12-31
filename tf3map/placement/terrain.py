"""16 m terrain analysis grid, landmass/province extraction, and 4 m footprint checks."""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from tf3map.common import PX_FINE

from .config import (
    BRIDGE,
    C,
    CHECK,
    DX,
    HILLS,
    ISLET_KM2,
    ISLET_SITE_KM2,
    KARST,
    MASS_KM2,
    MESA,
    PLAIN,
    PLATEAU,
    R_SEA,
    RANGE,
    ROUTE,
    TOWN,
    WATER,
)
from .economy import INDUSTRIES
from .geometry import FIELD_PLOTS, FIELD_TAGS, has_dry_field_orientation, ind_dry_radius
from .grid import Cell, blur, conv_same, disk_kernel, dist_to, edt, window
from .kernels import _accum, _dijkstra, _drain, _flood


class Terrain:
    """Terrain features and derived masks on the 16 m analysis grid."""

    def __init__(self, prefix: str) -> None:
        # Pre-declare attributes populated later by region analysis, town detection, or CLI setup.
        self.region: np.ndarray | None = None
        self.reg: list[dict[str, Any]] = []
        self.ridges: dict[int, dict[str, Any]] | None = None
        self.unit: np.ndarray | None = None
        self.main_unit: int = -1
        self.passes: list[tuple[Cell, float, bool]] = []
        self.off: set[str] = set()
        self.fallback: dict[str, str] = {}
        self.stand_in: set[str] = set()

        with open(prefix + "_settings.json", encoding="utf-8") as f:
            settings: dict[str, Any] = json.load(f)
        s = settings["import_settings"]
        self.settings: dict[str, Any] = settings
        self.theme: str = settings.get("theme", "ria_coast")
        isl_theme = self.theme == "islands"
        with Image.open(prefix + "_heightmap.png") as im:
            v = np.asarray(im)
        lo, hi = float(s["Minimum Height"]), float(s["Maximum Height"])
        self.hf: np.ndarray = lo + v.astype(np.float32) * np.float32((hi - lo) / 65535.0)
        n = self.hf.shape[0]
        if self.hf.shape != (n, n) or (n - 1) % C != 0:
            raise ValueError(f"square 4k+1 heightmap expected, got shape {self.hf.shape}")
        self.n: int = n
        self.half: float = (n - 1) * PX_FINE / 2
        self.km2: float = ((n - 1) * PX_FINE / 1000) ** 2
        gy, gx = np.gradient(self.hf, PX_FINE)
        s4 = np.hypot(gx, gy)
        del gy, gx
        self.s16: np.ndarray = ndimage.uniform_filter(s4, C + 1)        # 16 m mean slope at 4 m spacing
        del s4
        sub = np.s_[::C, ::C]
        self.h: np.ndarray = ndimage.uniform_filter(self.hf, C + 1)[sub]
        self.slope: np.ndarray = self.s16[sub]
        hmin = ndimage.minimum_filter(self.hf, C + 1)[sub]
        self.hmax: np.ndarray = ndimage.maximum_filter(self.hf, C + 1)[sub]
        nc = self.nc = self.h.shape[0]
        self.land: np.ndarray = hmin > 0.5                               # every 4 m pixel dry
        wet = self.wet = self.h < 0
        # sea = opening of the water by R_SEA, largest body; the rest is river
        core = ndimage.distance_transform_edt(wet) * DX > R_SEA
        lab, nl = ndimage.label(core)
        if nl:
            core = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        self.sea: np.ndarray = wet & (ndimage.distance_transform_edt(~core) * DX <= R_SEA + DX)
        self.river: np.ndarray = wet & ~self.sea
        if isl_theme:                        # no rivers: narrow straits, lagoons and inlets are sea too
            lab, nl = ndimage.label(wet, structure=np.ones((3, 3)))      # (a crater lake is not)
            self.sea = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1 if nl else wet.copy()
            self.river = np.zeros_like(wet)
        self.d_sea: np.ndarray = edt(self.sea)
        self.d_river: np.ndarray = edt(self.river)
        self.d_water: np.ndarray = edt(wet)
        self.d_land: np.ndarray = edt(~wet)                              # for water cells: to the shore
        self.d_mouth: np.ndarray = edt(self.river & ndimage.binary_dilation(self.sea, iterations=2))
        # river heads (where the water ends inland; a creek valley goes on
        # above): per river, its water cell farthest from the sea
        lab, nl = ndimage.label(self.river, structure=np.ones((3, 3)))
        heads: list[Cell] = []
        if nl:
            sz = np.bincount(lab.ravel(), minlength=nl + 1)
            for k, c in enumerate(ndimage.maximum_position(self.d_sea, lab, np.arange(1, nl + 1)), 1):
                if sz[k] * DX * DX >= 0.05e6:
                    heads.append((int(c[0]), int(c[1])))
        self.heads: list[Cell] = heads
        self.d_head: np.ndarray = dist_to(heads, wet.shape)
        self.harbours: list[Cell] = [self.cell(x, y) for x, y in settings.get("deep_harbours_xy_m", [])]
        self.d_harbour: np.ndarray = dist_to(self.harbours, wet.shape)
        i = np.arange(nc)
        e = np.minimum(i, nc - 1 - i) * DX
        self.d_edge: np.ndarray = np.minimum(e[:, None], e[None, :])
        w = 2 * int(500 / DX) + 1
        self.relief: np.ndarray = ndimage.maximum_filter(self.h, w) - ndimage.minimum_filter(self.h, w)
        # volcano (islands theme): the biome layer MAP_volcano.png, for flank villages
        self.volcano: np.ndarray = np.zeros(wet.shape, bool)
        p = prefix + "_volcano.png"
        if isl_theme and os.path.exists(p):
            with Image.open(p) as im:
                m = np.asarray(im.convert("L")) > 127
            if m.shape == self.hf.shape:
                self.volcano = ndimage.uniform_filter(m.astype(np.float32), C + 1)[::C, ::C] > 0.3
        # flat ground = connected gentle (< 4 %) dry land; big flats >= 0.3 km^2
        self.flat: np.ndarray = self.land & (self.slope < 0.04) & (self.h > 0.5)
        lab, nl = ndimage.label(self.flat)
        area = np.bincount(lab.ravel()) * DX * DX / 1e6
        area[0] = 0.0
        self.d_bigflat: np.ndarray = edt(area[lab] >= 0.3)
        # relative depth of the open sea (rank 0..1 among cells >= 350 m
        # offshore): absolute depths are small on a shallow silty coast
        m = self.sea & (self.d_land >= 350)
        self.depth_rank: np.ndarray = np.zeros(self.h.shape)
        if m.any():
            order = np.argsort(-self.h[m], kind="stable")
            r = np.empty(order.size)
            r[order] = np.arange(order.size) / max(1, order.size - 1)
            self.depth_rank[m] = r
        self.coastal: np.ndarray = 0.6 + 0.4 * np.exp(-self.d_sea / 4000)       # coastal lowland preference
        # contour directions for angles (gradient of the smoothed surface)
        gy, gx = np.gradient(blur(self.h, 200), DX)
        self.gx: np.ndarray = gx
        self.gy: np.ndarray = -gy                                        # east, north
        gy, gx = np.gradient(blur(np.minimum(self.d_sea, 3000), 100), DX)
        self.cx: np.ndarray = gx
        self.cy: np.ndarray = -gy
        self._disk: dict[tuple[str, float], np.ndarray] = {}
        self._den: dict[float, np.ndarray] = {}
        self.fields: dict[str, np.ndarray] = {
            "slope": self.slope,
            "land": self.land.astype(np.float32),
            "dry_slope": np.where(self.land, self.slope, 0).astype(np.float32),
            "flat3": (self.land & (self.slope < 0.03)).astype(np.float32),
            "flat4": (self.land & (self.slope < 0.04)).astype(np.float32),
            "rough4": (self.land & (self.slope >= 0.04)).astype(np.float32),
            "steep20": (self.slope > 0.20).astype(np.float32),
            "steep25": (self.slope > 0.25).astype(np.float32),
            "hilly": (self.relief >= 80).astype(np.float32),
        }
        self._plateaus()
        self._hydro()
        self._zones()
        self._landmasses()
        self._bays()
        self._archipelagos(prefix)
        self._islets()
        self._hill_regions()

    def _landmasses(self) -> None:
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
        self.mass_lab: np.ndarray = np.where(wet, 0, lab)
        km2 = cnt * DX * DX / 1e6
        big = int(np.argmax(cnt))
        keep: dict[int, str] = {big: "main"}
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
        self.masses: dict[int, dict[str, Any]] = {k: dict(id=k, km2=float(km2[k]), kind=v) for k, v in keep.items()}
        self.main: np.ndarray = ~wet & np.isin(lab, list(keep))

    def keep_masses(self, ids: Iterable[int]) -> list[dict[str, Any]]:
        """Town landmasses without a town (ids = those with one) become
        island land: ship-served sites only. Returns the dropped ones."""
        id_set = set(ids)
        gone = [self.masses.pop(k) for k in [k for k in self.masses if k not in id_set]]
        for g in gone:
            m = self.mass_lab == g["id"]
            self.main &= ~m
            self.islands |= m
        if gone:
            self._islets(gone)
            self._hill_regions()
        return gone

    def _islets(self, gone: Iterable[dict[str, Any]] = ()) -> None:
        """Islets for island sites, >= ISLET_SITE_KM2, largest first: in the
        islands theme all land off the town landmasses, else only landmasses
        that got no town (gone)."""
        self.islets: list[dict[str, Any]] = []
        gone_list = list(gone)
        if self.theme == "islands":
            isl = self.islands
        elif gone_list:
            isl = np.isin(self.mass_lab, [g["id"] for g in gone_list])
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

    def _plateaus(self) -> None:
        """Plateau tops: see PLATEAU. Sets rise (m above the lowest ground
        within r_low), plateau mask and plateau_id (component label)."""
        P, nc = PLATEAU, self.nc
        hs = ndimage.gaussian_filter(self.h, 2)
        f = 4                                                        # on a 64 m grid for speed
        low = ndimage.minimum_filter(hs[::f, ::f], size=2 * int(P["r_low"] / (DX * f)) + 1)
        low = np.repeat(np.repeat(low, f, 0), f, 1)[:nc, :nc]
        self.rise: np.ndarray = self.h - np.maximum(low, 0.0)
        higher = ndimage.maximum_filter(hs, 2 * int(500 / DX) + 1) - hs
        ds = self.disk("slope", 100)
        cl, _ = ndimage.label(self.land & (self.slope < P["climb"]))   # a way down
        lowland = self.land & (self.rise < 20) & (self.slope < 0.04)
        reach_l = np.unique(cl[lowland])
        reach = np.isin(cl, reach_l[reach_l > 0])
        steep = self.disk("steep20", 160) > 0.15
        cliff = ndimage.maximum_filter((self.slope > 0.7).astype(np.uint8), 2 * int(120 / DX) + 1) > 0
        self.plateau: np.ndarray = np.zeros(self.h.shape, bool)
        self.plateau_id: np.ndarray = np.zeros(self.h.shape, int)
        n0 = 0
        for top_s, rise0, above, edge, share, area_min, opening, way in (
            (P["top_slope"], P["rise"][0], P["above"], steep, P["rim"], P["area"], 0, reach),
            (P["block_slope"], P["block_rise"], P["block_above"], cliff, P["cliff_rim"], P["area"], 1, True),
        ):
            top = (
                self.land & (ds < top_s) & (self.rise >= rise0) & (self.rise <= P["rise"][1])
                & (higher <= above) & ~self.plateau
            )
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

    def _hydro(self) -> None:
        """Drainage on the 16 m grid, the sea as outlet (rivers included)."""
        rec, order = _flood(self.h.astype(np.float64), self.sea)
        cell_km2 = DX * DX / 1e6
        A = _accum(rec, order, np.full(rec.size, cell_km2))
        rel = _accum(rec, order, self.relief.ravel().astype(np.float64))
        mouth, top2, md = _drain(rec, order, self.sea.ravel(), A)
        sh = self.h.shape
        self.rec: np.ndarray = rec
        self.A: np.ndarray = A.reshape(sh)
        self.up_relief: np.ndarray = (rel * cell_km2 / A).reshape(sh)
        self.mouth: np.ndarray = mouth
        self.top2: np.ndarray = top2.reshape(sh)
        self.main_donor: np.ndarray = md
        self.chan: np.ndarray = (self.A >= 2.0) & ~self.sea          # streams with >= 2 km^2
        self.d_chan: np.ndarray = edt(self.chan)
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
        self.basin: np.ndarray = lab.reshape(sh)
        self.basin_mouths: list[Cell] = [divmod(int(m), self.nc) for m in big]

    def _zones(self) -> None:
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
        rng = (
            ndimage.binary_dilation(core, disk_kernel(400).astype(bool)) & land & (self.relief >= 80)
            if core.any() else core
        )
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
        self.zone: np.ndarray = z
        self.karst_density: np.ndarray = self.disk("tower", 1200)

    def _bays(self) -> None:
        """Bay depth: sea route (m) from the open sea (>= 1.2 km offshore or
        at the map edge) to every sea cell."""
        open_ = self.sea & ((self.d_land >= 1200) | (self.d_edge <= DX))
        init = np.where(open_, 0.0, np.inf)
        z = np.zeros(self.h.shape)
        cost, *_ = _dijkstra(
            z, self.sea, np.zeros(self.h.shape, np.bool_), np.ones(self.h.shape), init, z,
            DX, 1e9, 0.0, 0.0, 1.0, 0.0, 0.0, -1, 0.0,
        )
        self.bay: np.ndarray = np.where(np.isfinite(cost), cost, 0.0)

    def _archipelagos(self, prefix: str) -> None:
        """Clusters of small islands (Ha Long-style karst islands)."""
        p = prefix + "_islands.png"
        if self.theme == "islands":
            isl = ~self.wet & ~self.main
        elif os.path.exists(p):
            with Image.open(p) as im:
                m = np.asarray(im.convert("L")) > 127
            if m.shape == self.hf.shape:
                isl = ndimage.uniform_filter(m.astype(np.float32), C + 1)[::C, ::C] > 0.3
            else:
                lab, nl = ndimage.label(~self.wet)
                big = np.argmax(np.bincount(lab.ravel())[1:]) + 1 if nl else 0
                isl = ~self.wet & (lab != big)
        else:
            lab, nl = ndimage.label(~self.wet)
            big = np.argmax(np.bincount(lab.ravel())[1:]) + 1 if nl else 0
            isl = ~self.wet & (lab != big)
        isl &= ~self.wet                     # (bridgeable islands count too)
        self.islands: np.ndarray = isl
        self.archipelagos: list[dict[str, Any]] = []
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
            self.archipelagos.append(dict(
                mask=cells, n=n_small, area=float(area[ids].sum()),
                centre=(int(ii.mean()), int(jj.mean())), lab=lab, ids=ids,
            ))
        self.archipelagos.sort(key=lambda a: -a["n"])

    def _hill_regions(self) -> None:
        """Hill, range and mesa country split into regions >= 3 km^2."""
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
        self.regions: list[dict[str, Any]] = []
        for k, val in enumerate(u):
            if val == 0 or area[k] < 3.0:
                continue
            m = inv == k
            zz = z[m]
            maj = int(np.bincount(zz[zz != WATER], minlength=6).argmax())
            ii, jj = np.nonzero(m)
            self.regions.append(dict(mask=m, area=float(area[k]), zone=maj, centre=(int(ii.mean()), int(jj.mean()))))
        self.regions.sort(key=lambda r: -r["area"])

    def disk(self, name: str, r_m: float) -> np.ndarray:
        """Mean of a field over a disk of radius *r_m* (m), memoised."""
        key = (name, r_m)
        if key not in self._disk:
            k = disk_kernel(r_m)
            if r_m not in self._den:
                self._den[r_m] = conv_same(np.ones(self.h.shape), k)
            self._disk[key] = conv_same(self.fields[name].astype(np.float64), k) / self._den[r_m]
        return self._disk[key]

    def dry_slope(self, r_m: float) -> np.ndarray:
        """Mean slope of the dry part of a disk (as the 4 m check measures it)."""
        return self.disk("dry_slope", r_m) / np.maximum(self.disk("land", r_m), 1e-3)

    def xy(self, i: int, j: int) -> tuple[int, int]:
        """Analysis cell -> TF3 position (m), on the 4 m grid."""
        return int(round(j * DX - self.half)), int(round(self.half - i * DX))

    def ij(self, x: float, y: float) -> Cell:
        """TF3 position -> fine pixel (row, col)."""
        return int(round((self.half - y) / PX_FINE)), int(round((x + self.half) / PX_FINE))

    def cell(self, x: float, y: float) -> Cell:
        """TF3 position -> clamped 16 m analysis cell ``(i, j)``."""
        i, j = self.ij(x, y)
        return min(self.nc - 1, max(0, round(i / C))), min(self.nc - 1, max(0, round(j / C)))

    def stats(self, x: float, y: float, r_m: float) -> dict[str, Any]:
        """4 m footprint statistics of a disk of radius *r_m* around ``(x, y)``."""
        i, j = self.ij(x, y)
        sl, d2 = window(self.hf.shape, i, j, int(r_m / PX_FINE))
        disk = d2 * (PX_FINE / DX) ** 2 <= r_m * r_m
        ss, hw = self.s16[sl][disk], self.hf[sl][disk]
        dry = hw > 0.5
        c = self.cell(x, y)
        return dict(
            h=float(self.hf[i, j]),
            slope=float(ss[dry].mean()) if dry.any() else 0.0,
            rough=float((dry & (ss >= TOWN["flat_s"])).mean()),
            wet=float((hw < 0).mean()),
            dry=float(dry.mean()),
            d_sea=float(self.d_sea[c]),
            rise=float(self.rise[c]),
            main=bool(self.main[c]),
        )

    def water_run(self, a: Cell, b: Cell) -> tuple[float, bool]:
        """Longest water run (m) on the straight line between cells *a* and *b*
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


def town_mask(
    T: Terrain,
    h_max: float,
    edge: float | None = None,
    shore: float | None = None,
    loose: bool = False,
    anywhere: bool = False,
    mesa_ok: bool = False,
) -> np.ndarray:
    """Cells whose town footprint should pass (16 m pre-check)."""
    rough = T.disk("rough4", TOWN["r_fp"])
    dry = T.disk("land", TOWN["r_fp"])
    ms = T.dry_slope(TOWN["r_fp"])
    r_max, d_min, s_max = TOWN["loose"] if loose else (TOWN["rough"], TOWN["dry"], TOWN["slope"])
    return (
        T.land & (anywhere or T.main) & (T.slope < TOWN["flat_s"] + 0.01 * loose) & (rough <= r_max)
        & (dry >= d_min) & (ms < s_max) & (T.d_water >= (shore or TOWN["shore"])) & (T.h < h_max)
        & (T.d_head >= TOWN["head"]) & (T.d_edge >= (edge or TOWN["edge"])) & (T.zone != RANGE)
        & ((T.zone != MESA) | mesa_ok)
    )


def village_mask(T: Terrain, relaxed: bool = False, anywhere: bool = False) -> np.ndarray:
    """Cells whose village footprint (TOWN village: 250 m) should pass."""
    V = TOWN["village"]
    r = V["r_fp"]
    r_max, d_min, s_max = V["relaxed"] if relaxed else (V["rough"], V["dry"], V["slope"])
    return (
        T.land & (anywhere or T.main) & (T.disk("rough4", r) <= r_max) & (T.disk("land", r) >= d_min)
        & (T.dry_slope(r) < s_max) & (T.h > 3) & (T.d_head >= TOWN["head"]) & (T.d_edge >= 600)
    )


def site_check(
    T: Terrain,
    x: float,
    y: float,
    kind: str,
    site: str = "",
) -> tuple[dict[str, Any], list[str]]:
    """The 4 m check shared by selection and validation.

    *kind* is ``"town"`` or an industry tag; *site* is ``"plateau"`` for a
    plateau site or ``"island"`` for a ship-served island site. Returns
    ``(stats, problems)``.
    """
    if kind == "town":
        V = TOWN["village"]
        st = T.stats(x, y, V["r_fp"] if site in ("village", "village_r") else TOWN["r_fp"])
        bad: list[str] = []
        rough, dry, slope = (
            (V["rough"], V["dry"], V["slope"]) if site == "village"
            else V["relaxed"] if site == "village_r"
            else TOWN["loose"] if site == "loose"
            else (TOWN["rough"], TOWN["dry"], TOWN["slope"])
        )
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
    # Exact TF3 building-pad + street + skirt dry clearance on the 4 m heightmap
    r_pad = ind_dry_radius(kind) - 10.0
    st_pad = T.stats(x, y, r_pad)
    if st_pad["wet"] > 0.0:
        bad.append(f"building/skirt envelope hits water within {r_pad:.0f} m ({st_pad['wet'] * 100:.1f}% wet)")
    if kind in FIELD_PLOTS:
        if not has_dry_field_orientation(T, kind, x, y):
            bad.append("no orientation keeps all TF3 field plots dry (>= 0.8 m)")
    elif kind in FIELD_TAGS:
        st_fld = T.stats(x, y, 175.0)
        if st_fld["dry"] < 0.85:
            bad.append(f"field zone only {st_fld['dry'] * 100:.0f}% dry within 175 m")
    if site == "plateau" and st["rise"] < PLATEAU["rise"][0] - 10:
        bad.append(f"only {st['rise']:.0f} m above the lowland")
    if not st["main"] and site != "island":          # island sites ship by water
        bad.append("not on a town landmass")
    return st, bad
