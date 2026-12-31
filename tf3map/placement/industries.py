"""Industry placement, plateau reservation, corridor/gap checks, and post-placement pulling."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .config import (
    APPROACH,
    CHAIN_FLAG,
    CHAIN_MAX,
    CORRIDOR,
    DX,
    EDGE_GAP,
    FAR_GAP,
    FIELD_GAP,
    FIELD_RULES,
    HILL_RULES,
    HOME_OFF,
    IND_GAP,
    LEVELS,
    MESA,
    MST_ROAD_FIELD_GAP,
    MST_ROAD_GAP,
    PLATEAU,
    RANGE,
    TOWN_GAP,
)
from .economy import INDUSTRIES
from .geometry import (
    FIELD_MAX_R,
    FIELD_PLOTS,
    FIELD_TAGS,
    IND_GEOM,
    field_plot_water_stats,
    ind_dry_radius,
    sample_hf,
    wrap_pi,
)
from .grid import Cell, block, cdist, dist_to, edt, gauss, log, pick, seg_dist, smooth_noise, window
from .names import name_industries
from .routing import Router, mst_checks, units
from .rules import RULES, chain_w, rule_plateau, zone_weight
from .terrain import Terrain, site_check

PlacedEntry = tuple[int, int, int, str]


def town_gap(t: Mapping[str, Any], tag: str) -> float:
    """Distance an industry keeps from a town (m), scaling with town size and field rules."""
    return (
        TOWN_GAP + 300 * max(0.0, sum(t["size"]) / 3 - 0.7)
        + (200.0 if INDUSTRIES[tag]["rule"] in FIELD_RULES and not INDUSTRIES[tag]["water"] else 0.0)
    )


def reserve_plateaus(
    T: Terrain,
    counts: Mapping[str, int],
    rng: np.random.Generator,
    towns: Sequence[Mapping[str, Any]] = (),
) -> dict[str, list[PlacedEntry]]:
    """Reserve plateau-top sites (one per top, up to ``PLATEAU['max_sites']``, hill_pad first)."""
    tops = len(np.unique(T.plateau_id[T.plateau]))
    log(
        f"  plateau tops: {tops}" + (
            f" ({T.plateau.sum() * DX * DX / 1e6:.1f} km^2)" if tops
            else " - plateau industries use their normal rules"
        )
    )
    out: dict[str, list[PlacedEntry]] = {}
    used: set[int] = set()
    pts: list[Cell] = []
    for tag in sorted(
        (k for k in INDUSTRIES if INDUSTRIES[k].get("plateau") and counts[k] > 0),
        key=lambda k: INDUSTRIES[k]["rule"] != "hill_pad",
    ):
        if len(used) >= min(PLATEAU["max_sites"], tops):
            break
        noise = np.clip(1 + 0.25 * smooth_noise(T.h.shape, rng, 800), 0.4, 1.6)
        score = rule_plateau(T, INDUSTRIES[tag], 0) * noise
        score[~T.main | (T.d_water < 60) | (T.d_edge < EDGE_GAP) | np.isin(T.plateau_id, list(used))] = -np.inf
        for t in towns:                      # (demand mode: towns are placed first)
            block(score, *t["ij"], town_gap(t, tag))
        if pts:                              # spread over the plateau groups
            score = np.where(
                np.isfinite(score),
                score * (0.15 + 0.85 * (1 - np.exp(-dist_to(pts, T.h.shape) / 3000))),
                -np.inf,
            )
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


class Placer:
    """Industry placement against towns: route fields, gaps, corridors, and rollback."""

    def __init__(
        self,
        T: Terrain,
        R: Router,
        towns: Sequence[dict[str, Any]],
        rng: np.random.Generator,
        counts: Mapping[str, int] | None = None,
        future: bool = False,
    ) -> None:
        self.T: Terrain = T
        self.R: Router = R
        self.rng: np.random.Generator = rng
        self.counts: Mapping[str, int] = counts or {}
        self.future: bool = future                     # processors left to the game: plan for them anyway
        self._links: dict[tuple[tuple[Cell, ...], tuple[Cell, ...]], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._rules: dict[tuple[str, int, str], np.ndarray] = {}
        self._town_fields: dict[tuple[Cell, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._mst_fields: dict[tuple[Cell, ...], np.ndarray] = {}
        self._angle_cache: dict[tuple[str, int, int, str, int, bool], float] = {}
        self.placed: dict[str, list[PlacedEntry]] = {k: [] for k in INDUSTRIES}
        self.corr: list[tuple[Cell, Cell]] = []        # (industry cell, town cell)
        self.unplaced: list[tuple[str, int, str]] = []
        self.home: dict[str, int] = {}                 # tag -> home region id (interaction regions)
        self.fill_extra: int = 0
        self.cover_pull: bool = False
        self.fill_cap: int | None = None
        self.gap_goal: float | None = None
        self.dead_fill_cap: int | None = None
        self.stand_in_ok: bool = False                 # economy stand-ins only where primary failed
        self.rule_override: dict[str, str] = {}        # tag -> terrain rule name instead of its own
        self.ship_land: np.ndarray | None = None       # extra land for ship-served (island) sites
        self._landing: np.ndarray | None = None
        self.towns: list[dict[str, Any]] = []
        self.town_len: np.ndarray = np.empty(0)
        self.town_src: np.ndarray = np.empty(0)
        self.approach: np.ndarray = np.empty(0)
        self.mst_d: np.ndarray = np.empty(0)
        self.big: np.ndarray = np.empty(0)
        self.set_towns(towns)

    def set_towns(self, towns: Sequence[dict[str, Any]]) -> None:
        """Recompute town road approach and big-town proximity fields for *towns*."""
        T, R = self.T, self.R
        self.towns = list(towns)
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
        # Distance (m) from passing town-to-town street MST road corridors so no
        # land industry (or its fields) can spawn across a town road bottleneck.
        if key not in self._mst_fields:
            _, res = mst_checks(T, R, [t["ij"] for t in towns])
            mst_cells = [c for r in res if not r.get("sea") and r["ok"] for c in r["path"]]
            self._mst_fields[key] = dist_to(mst_cells, T.h.shape)
        self.mst_d = self._mst_fields[key]
        big = np.zeros(T.h.shape)
        for t in towns:
            sl, d2 = window(T.h.shape, *t["ij"], int(3600 / DX))
            big[sl] = np.maximum(big[sl], sum(t["size"]) / 9 * gauss(np.sqrt(d2), 1200, 1000))
        self.big = big

    def town_factor(self, mode: str) -> np.ndarray | float:
        """Town distance multiplier for ``near``, ``far``, ``big``, or ``any``."""
        L = np.where(np.isfinite(self.town_len), self.town_len, 1e9)
        if mode == "near":
            return 0.3 + gauss(L, 1800, 1500)
        if mode == "far":
            return np.clip((L - 1000) / 3000, 0.15, 1)
        if mode == "big":
            return 0.2 + self.big
        return 1.0

    def gap(self, tag: str) -> float:
        """Minimum separation (m) from other industries for *tag*."""
        return FIELD_GAP if INDUSTRIES[tag]["rule"] in FIELD_RULES else IND_GAP

    def excluded(
        self,
        score: np.ndarray,
        tag: str,
        own_spacing: float,
        lv: int = 0,
        site: str = "",
    ) -> np.ndarray:
        """Apply hard masks: landmass, shore/edge gaps, towns, and already-placed industries."""
        T, spec = self.T, INDUSTRIES[tag]
        d_wmin = ind_dry_radius(tag)
        if site == "island":
            isl = T.islands if self.ship_land is None else T.islands | self.ship_land
            score[~isl | (T.d_water < d_wmin) | (T.d_edge < EDGE_GAP)] = -np.inf
        elif not spec["water"]:
            d_w_req = (FIELD_MAX_R[tag] + 10.0) if (tag in FIELD_MAX_R and lv < 2) else d_wmin
            mst_gap = (MST_ROAD_FIELD_GAP if tag in FIELD_TAGS else MST_ROAD_GAP) * (0.82 if lv >= 3 else 1.0)
            score[~T.main | (T.d_water < d_w_req) | (T.d_edge < EDGE_GAP) | (self.mst_d < mst_gap)] = -np.inf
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

    def corridor_ok(self, c: Cell, tag: str) -> bool:
        """Check road corridor from *c* to its town is clear of other industries and corridors."""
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

    def accept(self, tag: str, site: str = "") -> Callable[[int, int], bool]:
        """Return the 4 m + road-approach + corridor acceptance predicate for *tag*."""
        T = self.T

        def f(i: int, j: int) -> bool:
            if site_check(T, *T.xy(i, j), tag, site)[1]:
                return False
            if site == "island" and self.R.ship:         # a road (grade <= 10 %) down to its landing
                return bool(self.landing()[i, j] <= 3000)
            if INDUSTRIES[tag]["water"] or site == "island":
                return True
            return bool(self.approach[i, j]) and self.corridor_ok((i, j), tag)

        return f

    def invalidate_landing(self) -> None:
        """Clear the cached shore-landing distance field after modifying ``T.islands`` or ``ship_land``."""
        self._landing = None

    def landing(self) -> np.ndarray:
        """Road length (m) from the shore of the island land (ship-served sites)."""
        if self._landing is None:
            isl = self.T.islands if self.ship_land is None else self.T.islands | self.ship_land
            self._landing = self.R.run(np.where(self.R.shore & isl, 0.0, np.inf), mode="road")[1]
        return self._landing

    def add(self, tag: str, pts: Sequence[Cell], lv: int, site: str = "") -> None:
        """Record newly placed cells *pts* for *tag* and register their town corridors."""
        for i, j in pts:
            self.placed[tag].append((i, j, lv, site))
            if not INDUSTRIES[tag]["water"] and site != "island" and self.town_src[i, j] >= 0:
                self.corr.append(((i, j), divmod(int(self.town_src[i, j]), self.T.nc)))

    def pop_placed(self, tag: str, index: int = -1) -> tuple[PlacedEntry, list[tuple[Cell, Cell]]]:
        """Remove placed entry at *index* for *tag* and detach its corridor records."""
        entry = self.placed[tag].pop(index)
        cell = entry[:2]
        removed_corr = [c for c in self.corr if c[0] == cell]
        self.corr = [c for c in self.corr if c[0] != cell]
        return entry, removed_corr

    def restore_placed(
        self,
        tag: str,
        index: int,
        entry: PlacedEntry,
        corr: Sequence[tuple[Cell, Cell]],
    ) -> None:
        """Restore a previously popped placed entry and its corridor records."""
        self.placed[tag].insert(index, entry)
        self.corr.extend(corr)

    def truncate_placed(self, tag: str, n0: int) -> None:
        """Roll back placed entries for *tag* to length *n0*, dropping their corridors."""
        while len(self.placed[tag]) > n0:
            self.pop_placed(tag)

    def members(self, group: Sequence[str]) -> tuple[list[Cell], list[Cell]]:
        """Split placed cells of input *group* into ``(land_cells, water_cells)``."""
        land = [p[:2] for t in group for p in self.placed[t] if not INDUSTRIES[t]["water"]]
        water = [p[:2] for t in group for p in self.placed[t] if INDUSTRIES[t]["water"]]
        return land, water

    def link_weight(self, group: Sequence[str], lv: int) -> np.ndarray | float:
        """Route pull towards an input *group*, penalising detours > CHAIN_FLAG and sea crossings."""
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
            self._links[key] = (
                np.where(fin, chain_w(np.where(fin, cost, 0.0)), -1.0).astype(np.float32), far, cost,
            )
        w0, far, cost = self._links[key]
        w = np.where(w0 >= 0, w0, 0.0 if lv < 3 else 0.01)
        if lv < 3:
            w = np.where(cost > CHAIN_MAX[lv], 0.0, w)
        return w * np.where(far, (0.0, 0.0, 0.3, 1.0)[lv], 1.0)

    def place(
        self,
        tag: str,
        n: int,
        lv_from: int = 0,
        near: np.ndarray | None = None,
        quiet: bool = False,
        site: str = "",
        lv_to: int = LEVELS - 1,
    ) -> int:
        """Place up to *n* instances of *tag* across relax levels ``lv_from..lv_to``."""
        T, spec = self.T, INDUSTRIES[tag]
        if tag in T.off or (tag in T.stand_in and not self.stand_in_ok):
            return 0
        linked = [t for g in spec["needs"] for t in g] + list(spec["near"])
        base = self.town_factor(spec["town"]) * np.clip(1 + 0.25 * smooth_noise(T.h.shape, self.rng, 800), 0.4, 1.6)
        others = [p[:2] for k, v in self.placed.items() if k not in linked for p in v]
        if others:                           # spread over the map, away from unrelated industries
            base = base * (1 - 0.5 * np.exp(-dist_to(others, T.h.shape) / 2500))
        if near is not None:
            base = base * near
        if self.home.get(tag) and T.region is not None:   # island specialisation: its home region first
            base = base * np.where(T.region == self.home[tag], 1.0, HOME_OFF)
        if self.cover_pull and spec["rule"] in HILL_RULES:   # resources out into the gaps
            d = dist_to([t["ij"] for t in self.towns] + [p[:2] for v in self.placed.values() for p in v], T.h.shape)
            base = base * (0.3 + 0.7 * np.clip(d / 4000.0, 0, 1))
        co: list[tuple[str, ...]] = []       # the other inputs of the processors this one feeds
        for k, sp in INDUSTRIES.items():
            if (
                (self.counts.get(k, 0) > 0 or self.future and k not in T.off)
                and any(tag in g for g in sp["needs"])
            ):
                co += [g for g in sp["needs"] if tag not in g and g not in co]
        zw = zone_weight(T, spec["rule"]) if site != "island" else 1.0
        diag: list[tuple[int, float, float, int]] = []
        got = 0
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
            diag.append((
                lv,
                float(np.isfinite(terrain).sum() * DX * DX / 1e4),
                float(np.isfinite(score).sum() * DX * DX / 1e4),
                fails,
            ))
            if new and lv and not quiet:
                log(f"  {tag}: {len(new)} placed at relax level {lv}")
        if got < n and not quiet:
            lv, a_t, a_s, fails = diag[-1]
            why = (
                f"no site even at relax level {LEVELS - 1}: {a_t:.0f} ha fit the '{spec['rule']}' terrain rule, "
                f"{a_s:.0f} ha left after the gaps to towns and industries"
                + (", edge and harbour" if spec["water"] else ", mainland and edge")
                + f", {fails} candidate cells failed the 4 m, road-approach or corridor check"
            )
            self.unplaced.append((tag, n - got, why))
            log(f"  {tag}: {n - got}/{n} not placed yet: {why}")
        return got


def place_industries(
    T: Terrain,
    R: Router,
    towns: Sequence[dict[str, Any]],
    counts: dict[str, int],
    rng: np.random.Generator,
    reserved: Mapping[str, Sequence[PlacedEntry]] | None = None,
    future: bool = False,
    fixed: bool = False,
    home: Mapping[str, int] | None = None,
) -> Placer:
    """Place requested industry *counts* in topological scarcity order and return the ``Placer``."""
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

    def scarcity(k: str) -> float:
        if counts[k] <= 0:
            return 0.0
        s = RULES[INDUSTRIES[k]["rule"]](T, INDUSTRIES[k], 0)
        ok = np.isfinite(s) & (T.main | T.wet) & (T.d_edge >= EDGE_GAP)
        return float(ok.sum() / counts[k])

    area = {k: scarcity(k) for k in INDUSTRIES}
    order: list[str] = []
    done: set[str] = set()
    while len(order) < len(INDUSTRIES):
        ready = [
            k for k in INDUSTRIES if k not in done           # every wanted input type placed first
            and all(t in done for g in INDUSTRIES[k]["needs"] for t in g if counts[t] > 0)
        ]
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
        if r is not None and T.region is not None and not any(int(T.region[t["ij"]]) == r["id"] for t in towns):
            if P.place(tag, 1, near=r["mask"].astype(float), quiet=True, site="island"):    # town-less home: by ship
                log(f"  {tag}: island site in its home region, {r['name']}, at {T.xy(*P.placed[tag][-1][:2])}")
        P.place(tag, n - len(P.placed[tag]))
        fb, short = T.fallback.get(tag), n - len(P.placed[tag])
        if fb and short > 0:                 # the game's stand-in where the primary finds no site
            P.stand_in_ok = True
            got = P.place(fb, short, quiet=True)
            P.stand_in_ok = False
            if got:
                counts[tag] -= got
                counts[fb] = counts.get(fb, 0) + got
                log(f"  {tag}: {got} replaced by {fb} (the economy's placement fallback: no {tag} site)")
    return P


def far_inputs(P: Placer, tag: str, ij: Cell) -> float:
    """Largest chain-route cost (m) from *ij* to its nearest input of each group."""
    worst = 0.0
    for g in INDUSTRIES[tag]["needs"]:
        land, water = P.members(g)
        if land or water:
            worst = max(worst, float(P.R.chain_field(land, water)[0][ij]))
    return worst


def make_room(
    T: Terrain,
    picker: Any,
    P: Placer,
    towns: list[dict[str, Any]],
    counts: Mapping[str, int],
) -> list[dict[str, Any]]:
    """Drop gap-fill towns when needed for unplaced/far industries, then pull processors and raws."""
    def drop_and_place(tag: str, need: int, good: Callable[[], bool]) -> dict[str, Any] | None:
        nonlocal towns
        spec = INDUSTRIES[tag]
        land = np.isfinite(RULES[spec["rule"]](T, spec, 3)) & (np.asarray(zone_weight(T, spec["rule"])) > 0)
        fills = [
            s for s in picker.chosen if s.get("gapfill")     # (never a landmass's only town)
            and sum(T.mass_lab[t["ij"]] == T.mass_lab[s["ij"]] for t in picker.chosen) > 1
        ]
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
            P.truncate_placed(tag, n0)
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
            old, corr = P.pop_placed(tag, k)
            n0 = len(P.placed[tag])

            def after(tag_name: str = tag) -> float:
                return far_inputs(P, tag_name, P.placed[tag_name][-1][:2])

            how = ""
            if P.place(tag, 1, quiet=True) and after() < before - 500:
                how = "moved"
            else:
                P.truncate_placed(tag, n0)
                if before >= 10000:
                    gone = drop_and_place(tag, 1, lambda: after() < before - 3000)
                    how = f"moved, small town {gone['name']} dropped" if gone else ""
            if how:
                log(f"  {tag}: {how} - nearer its inputs (route cost {before / 1000:.1f} -> {after() / 1000:.1f} km)")
            else:
                P.restore_placed(tag, k, old, corr)
            break
    pull_inputs(T, P)
    if P.cover_pull:
        pull_raw(T, P)
    P.unplaced = [(t, n, why) for t, n, why in P.unplaced if len(P.placed[t]) < counts[t]]
    return towns


def pull_raw(T: Terrain, P: Placer) -> None:
    """Demand mode: pull far land raw inputs (> CHAIN_MAX[1]) closer to the processor they feed."""
    for tag in INDUSTRIES:
        for i, j, _, _ in list(P.placed[tag]):
            cost = None
            for g in INDUSTRIES[tag]["needs"]:
                for mtag in g:
                    if INDUSTRIES[mtag]["water"] or INDUSTRIES[mtag]["needs"] and mtag != "livestock_farm":
                        continue
                    for mi, mj, lv, site in list(P.placed[mtag]):
                        if cost is None:
                            cost = P.R.chain_field([(i, j)])[0]
                        c0 = float(cost[mi, mj])
                        if c0 <= CHAIN_MAX[1]:
                            continue
                        if (
                            P.home.get(mtag) and T.region is not None
                            and P.home[mtag] == int(T.region[mi, mj]) and np.isfinite(c0)
                        ):
                            continue         # in its home region (specialisation): it ships
                        k = next((idx for idx, p in enumerate(P.placed[mtag]) if p[:2] == (mi, mj)), None)
                        if k is None:
                            continue
                        old, corr = P.pop_placed(mtag, k)
                        d = dist_to([(i, j)], T.h.shape)
                        ok = False
                        if P.place(mtag, 1, near=np.exp(-(d / 4000.0) ** 2), quiet=True):
                            new = P.placed[mtag][-1][:2]
                            c1 = float(cost[new])
                            ok = c1 <= c0 - 2000
                            if ok:
                                log(
                                    f"  {mtag}: moved towards the {tag} it feeds (route cost {c0 / 1000:.1f} -> "
                                    f"{c1 / 1000:.1f} km)"
                                )
                            else:
                                P.pop_placed(mtag)
                        if not ok:
                            P.restore_placed(mtag, k, old, corr)


def pull_inputs(T: Terrain, P: Placer) -> None:
    """Pull far intermediate processor inputs (> CHAIN_MAX[1]) closer to the processor they supply."""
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
                old, corr = P.pop_placed(mtag, k)
                d = dist_to([(i, j)], T.h.shape)
                ok = False
                if P.place(mtag, 1, near=np.exp(-(d / 4000.0) ** 2), quiet=True):
                    new = P.placed[mtag][-1][:2]
                    land2, water2 = P.members(g)
                    link1 = float(P.R.chain_field(land2, water2)[0][i, j])
                    own1 = far_inputs(P, mtag, new)
                    ok = link1 <= link0 - 2000 and own1 <= max(CHAIN_MAX[1], own0)
                    if ok:
                        log(
                            f"  {mtag}: moved towards the {tag} it supplies (route cost {link0 / 1000:.1f} -> "
                            f"{link1 / 1000:.1f} km; its own inputs {own1 / 1000:.1f} km)"
                        )
                    else:
                        P.pop_placed(mtag)
                if not ok:
                    P.restore_placed(mtag, k, old, corr)


def _road_approach_azimuth(T: Terrain, R: Router | None, P: Placer, i: int, j: int, site: str) -> float:
    """World azimuth (rad, +x=E, +y=N) of the buildable road leaving ``(i, j)``
    toward its nearest town (or nearest shore landing for island sites).
    Blends the immediate pocket/valley exit (~120 m) with the mid-field
    direction (~240 m) so sites tucked behind a spur aim down the true exit."""
    wx0, wy0 = T.xy(i, j)

    def _path_az(path: Sequence[Cell], d_near: float, d_mid: float) -> float | None:
        u_near: tuple[float, float] | None = None
        u_mid: tuple[float, float] | None = None
        for ci, cj in path[1:]:
            wx1, wy1 = T.xy(ci, cj)
            d = math.hypot(wx1 - wx0, wy1 - wy0)
            if u_near is None and d >= d_near:
                u_near = ((wx1 - wx0) / d, (wy1 - wy0) / d)
            if u_mid is None and d >= d_mid:
                u_mid = ((wx1 - wx0) / d, (wy1 - wy0) / d)
                break
        if u_near is not None and u_mid is not None:
            bx = 0.65 * u_near[0] + 0.35 * u_mid[0]
            by = 0.65 * u_near[1] + 0.35 * u_mid[1]
            if math.hypot(bx, by) > 1e-4:
                return math.atan2(by, bx)
        if u_near is not None:
            return math.atan2(u_near[1], u_near[0])
        wx1, wy1 = T.xy(*path[-1])
        if math.hypot(wx1 - wx0, wy1 - wy0) > 1.0:
            return math.atan2(wy1 - wy0, wx1 - wx0)
        return None

    if site != "island" and P.town_src[i, j] >= 0:
        tgt = divmod(int(P.town_src[i, j]), T.nc)
        if R is not None:
            rt = R.route((i, j), tgt)
            if rt["path"] and len(rt["path"]) >= 2:
                az = _path_az(rt["path"], 120.0, 240.0)
                if az is not None:
                    return az
        wx1, wy1 = T.xy(*tgt)
        return math.atan2(wy1 - wy0, wx1 - wx0)
    if R is not None:
        sl, _ = window(T.h.shape, i, j, int(2000 / DX))
        sh = np.argwhere(R.shore[sl])
        if len(sh):
            i0, j0 = sl[0].start, sl[1].start
            best_c = min(
                ((int(i0 + ri), int(j0 + rj)) for ri, rj in sh),
                key=lambda c: math.hypot(c[0] - i, c[1] - j),
            )
            rt = R.route((i, j), best_c)
            if rt["path"] and len(rt["path"]) >= 2:
                az = _path_az(rt["path"], 110.0, 200.0)
                if az is not None:
                    return az
            wx1, wy1 = T.xy(*best_c)
            return math.atan2(wy1 - wy0, wx1 - wx0)
    gx, gy = float(T.gx[i, j]), float(T.gy[i, j])
    if math.hypot(gx, gy) > 1e-4:
        return math.atan2(-gy, -gx)
    return 0.0


def orient_industry(
    T: Terrain,
    R: Router | None,
    P: Placer,
    tag: str,
    i: int,
    j: int,
    site: str,
    rng: np.random.Generator,
) -> float:
    """Choose TF3 rotation angle (rad, ``mat4.rotZ``) in ``[-pi, pi)`` for an industry
    using its exact game road-entrance / cross-street / dock geometry from ``IND_GEOM``."""
    geom = IND_GEOM.get(tag)
    wx0, wy0 = T.xy(i, j)
    if geom is None:
        return contour_angle(float(T.gx[i, j]), float(T.gy[i, j]), rng)

    if geom.get("water"):
        targets: list[tuple[float, float]] = []
        if tag == "oil_platform" and P.placed.get("oil_refinery"):
            targets = [T.xy(pi, pj) for pi, pj, *_ in P.placed["oil_refinery"]]
        if not targets and P.towns:
            targets = [(float(t["x"]), float(t["y"])) for t in P.towns]
        tx, ty = min(targets, key=lambda p: math.hypot(p[0] - wx0, p[1] - wy0)) if targets else (0.0, 0.0)
        tgt_az = math.atan2(ty - wy0, tx - wx0)
        dx0, dy0 = geom["dock"]
        rx0, ry0 = geom["runway"]
        best_a, best_cost = 0.0, 1e18
        for k in range(36):
            a = -math.pi + (k + 0.5) * (2.0 * math.pi / 36.0)
            ca, sa = math.cos(a), math.sin(a)
            dw_x, dw_y = dx0 * ca - dy0 * sa, dx0 * sa + dy0 * ca
            rw_x, rw_y = rx0 * ca - ry0 * sa, rx0 * sa + ry0 * ca
            water_pen = 0.0
            for s_m in (-260, -180, -100, 0, 100, 180, 260):
                h = sample_hf(T, wx0 + dw_x + s_m * rw_x, wy0 + dw_y + s_m * rw_y)
                if h > -2.0:
                    water_pen += 500.0 + 100.0 * (h + 2.0)
            dock_az = math.atan2(dw_y, dw_x) if math.hypot(dw_x, dw_y) > 1.0 else a
            da = abs(wrap_pi(dock_az - tgt_az))
            cost = water_pen + 10.0 * (da / math.pi)
            if cost < best_cost:
                best_cost, best_a = cost, a
        return wrap_pi(best_a)

    theta_road = _road_approach_azimuth(T, R, P, i, j, site)
    x0, x1, y0, y1 = geom["eq"]
    ex, ey = geom["ent"]
    cx0, cx1 = geom["cross_x"]
    has_cross = (cx1 - cx0) > 10.0
    h0 = sample_hf(T, wx0, wy0)

    pad_xs = np.linspace(x0 - 35.0, x1 + 35.0, 5)
    pad_ys = np.linspace(y0 - 35.0, y1 + 35.0, 5)
    pad_pts = [(float(lx), float(ly)) for lx in pad_xs for ly in pad_ys]
    cross_pts = [(float(lx), float(ey)) for lx in np.linspace(cx0, cx1, 9)]
    has_field_plots = tag in FIELD_PLOTS
    field_pts = (
        [(float(lx), float(ly)) for lx in (-160, -80, 0, 80, 160) for ly in (-160, -80, 80, 160)]
        if (tag in FIELD_TAGS and not has_field_plots)
        else ()
    )

    cands = [
        wrap_pi(theta_road),
        wrap_pi(theta_road + math.pi),
        wrap_pi(theta_road + math.pi / 2.0),
    ]
    cands += [wrap_pi(-math.pi + k * (2.0 * math.pi / 72.0)) for k in range(72)]

    best_a, best_cost = cands[0], 1e18
    for a in cands:
        ca, sa = math.cos(a), math.sin(a)

        def samp(lx: float, ly: float, _ca: float = ca, _sa: float = sa) -> float:
            return sample_hf(T, wx0 + lx * _ca - ly * _sa, wy0 + lx * _sa + ly * _ca)

        stub_az = wrap_pi(a - math.pi / 2.0)
        da_front = abs(wrap_pi(stub_az - theta_road))
        da_px = abs(wrap_pi(a - theta_road))
        da_mx = abs(wrap_pi(a + math.pi - theta_road))
        da_cross = min(da_px, da_mx)

        h_pad = [samp(lx, ly) for lx, ly in pad_pts]
        h_cr = [samp(lx, ly) for lx, ly in cross_pts]
        h_ent = samp(ex, ey)
        h_ex25 = samp(ex, ey - 25.0)
        h_ex65 = samp(ex, ey - 65.0)
        h_ex110 = samp(ex, ey - 110.0)
        h_exL = samp(ex - 28.0, ey - 75.0)
        h_exR = samp(ex + 28.0, ey - 75.0)
        h_back = samp(0.0, y1 + 40.0)

        h_pad_min, h_pad_max = min(h_pad), max(h_pad)
        h_cr_min, h_cr_max = min(h_cr), max(h_cr)
        pad_dh = h_pad_max - h_pad_min
        cross_dh = h_cr_max - h_cr_min
        exit_grade = max(
            abs(h_ex25 - h_ent) / 25.0,
            abs(h_ex65 - h_ent) / 65.0,
            max(0.0, h_ex110 - h_ent) / 110.0,
            max(0.0, (h_ent - h_ex110) / 110.0 - 0.12),
        )
        fan_up = max(0.0, max(h_ex65, h_ex110, h_exL, h_exR) - h_ent)

        cost = 0.0
        if h_pad_min < 1.2:
            cost += 1200.0 + 120.0 * (1.2 - h_pad_min)
        if h_cr_min < 1.2:
            cost += 1400.0 + 120.0 * (1.2 - h_cr_min)
        if min(h_ex25, h_ex65) < 1.2:
            cost += 1400.0 + 120.0 * (1.2 - min(h_ex25, h_ex65))
        if has_field_plots:
            n_wet, n_straddle = field_plot_water_stats(T, tag, wx0, wy0, a)
            cost += 3000.0 * n_straddle + 600.0 * n_wet
        elif field_pts:
            wet_f = sum(samp(lx, ly) < 0.8 for lx, ly in field_pts)
            cost += 18.0 * wet_f

        if has_cross:
            h_c0, h_c1 = h_cr[0], h_cr[-1]
            h_c0_30, h_c0_70, h_c0_105 = samp(cx0 - 30.0, ey), samp(cx0 - 70.0, ey), samp(cx0 - 105.0, ey)
            h_c1_30, h_c1_70, h_c1_105 = samp(cx1 + 30.0, ey), samp(cx1 + 70.0, ey), samp(cx1 + 105.0, ey)
            if min(h_c0_30, h_c1_30) < 1.2:
                cost += 1200.0 + 120.0 * (1.2 - min(h_c0_30, h_c1_30))
            g_c0 = max(
                abs(h_c0_30 - h_c0) / 30.0,
                abs(h_c0_70 - h_c0) / 70.0,
                max(0.0, h_c0_105 - h_c0) / 105.0,
            )
            g_c1 = max(
                abs(h_c1_30 - h_c1) / 30.0,
                abs(h_c1_70 - h_c1) / 70.0,
                max(0.0, h_c1_105 - h_c1) / 105.0,
            )
            g_road_end, g_other_end = (g_c1, g_c0) if da_px <= da_mx else (g_c0, g_c1)
            if g_road_end > 0.12:
                cost += 380.0 * (g_road_end - 0.12)
            if g_other_end > 0.18:
                cost += 25.0 * min(g_other_end - 0.18, 0.12)
            if min(g_c0, g_c1) > 0.12:
                cost += 420.0 * (min(g_c0, g_c1) - 0.12)

        if exit_grade > 0.13:
            cost += 260.0 * (exit_grade - 0.13)
        if fan_up > 4.0:
            cost += 4.5 * (fan_up - 4.0)

        da_eff = da_cross if has_cross else da_front
        cost += 36.0 * (da_eff / math.pi)
        if has_cross and da_cross > 1.0:
            cost += 45.0 * (da_cross - 1.0)
        if da_front > 1.75:
            cost += 65.0 * (da_front - 1.75)

        cost += 0.25 * cross_dh + 0.25 * abs(h_ent - h0) + 0.05 * pad_dh
        if pad_dh > 4.0 or abs(h_back - h_ent) > 3.0:
            if h_ent > h0:
                cost += 0.80 * (h_ent - h0)
            if h_ent > h_back:
                cost += 1.80 * (h_ent - h_back)

        if cost < best_cost:
            best_cost, best_a = cost, a
    return wrap_pi(best_a)


def contour_angle(gx: float, gy: float, rng: np.random.Generator, eps: float = 0.004) -> float:
    """Angle in ``(-pi/2, pi/2]`` of the contour through a point, random where level."""
    if math.hypot(gx, gy) < eps:
        return float(rng.uniform(-math.pi / 2, math.pi / 2))
    a = math.atan2(gy, gx) + math.pi / 2
    return (a + math.pi / 2) % math.pi - math.pi / 2


def industry_list(
    T: Terrain,
    P: Placer,
    rng: np.random.Generator,
    R: Router | None = None,
    legacy_angles: bool = False,
) -> list[dict[str, Any]]:
    """Materialise placed industries with angles, map coordinates, and suggested names."""
    out: list[dict[str, Any]] = []
    cache = P._angle_cache
    for tag in INDUSTRIES:
        spec = INDUSTRIES[tag]
        for i, j, lv, site in P.placed[tag]:
            if legacy_angles:
                if spec["water"]:
                    a = float(rng.uniform(-math.pi / 2, math.pi / 2))
                elif spec["rule"] == "coastal_plant":
                    a = contour_angle(float(T.cx[i, j]), float(T.cy[i, j]), rng, 1e-4)   # along the coast
                else:
                    a = contour_angle(float(T.gx[i, j]), float(T.gy[i, j]), rng)
            else:
                key = (tag, i, j, site, int(P.town_src[i, j]) if not spec["water"] else -1, R is not None)
                if key not in cache:
                    cache[key] = orient_industry(T, R, P, tag, i, j, site, rng)
                a = cache[key]
            x, y = T.xy(i, j)
            src = int(P.town_src[i, j]) if not spec["water"] else -1
            out.append(dict(tag=tag, ij=(i, j), x=x, y=y, angle=a, level=lv, site=site, town_src=src))
    name_industries(T, P.towns, out)
    return out
