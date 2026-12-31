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
    PLATEAU,
    RANGE,
    TOWN_GAP,
)
from .economy import INDUSTRIES
from .grid import Cell, block, cdist, dist_to, edt, gauss, log, pick, seg_dist, smooth_noise, window
from .names import name_industries
from .routing import Router, units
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
        self.placed: dict[str, list[PlacedEntry]] = {k: [] for k in INDUSTRIES}
        self.corr: list[tuple[Cell, Cell]] = []        # (industry cell, town cell)
        self.unplaced: list[tuple[str, int, str]] = []
        self.home: dict[str, int] = {}                 # tag -> home region id (interaction regions)
        self.fill_extra: int = 0
        self.cover_pull: bool = False
        self.fill_cap: int | None = None
        self.stand_in_ok: bool = False                 # economy stand-ins only where primary failed
        self.rule_override: dict[str, str] = {}        # tag -> terrain rule name instead of its own
        self.ship_land: np.ndarray | None = None       # extra land for ship-served (island) sites
        self._landing: np.ndarray | None = None
        self.towns: list[dict[str, Any]] = []
        self.town_len: np.ndarray = np.empty(0)
        self.town_src: np.ndarray = np.empty(0)
        self.approach: np.ndarray = np.empty(0)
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


def contour_angle(gx: float, gy: float, rng: np.random.Generator, eps: float = 0.004) -> float:
    """Angle in ``(-pi/2, pi/2]`` of the contour through a point, random where level."""
    if math.hypot(gx, gy) < eps:
        return float(rng.uniform(-math.pi / 2, math.pi / 2))
    a = math.atan2(gy, gx) + math.pi / 2
    return (a + math.pi / 2) % math.pi - math.pi / 2


def industry_list(T: Terrain, P: Placer, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Materialise placed industries with angles, map coordinates, and suggested names."""
    out: list[dict[str, Any]] = []
    for tag in INDUSTRIES:
        spec = INDUSTRIES[tag]
        for i, j, lv, site in P.placed[tag]:
            if spec["water"]:
                a = float(rng.uniform(-math.pi / 2, math.pi / 2))
            elif spec["rule"] == "coastal_plant":
                a = contour_angle(float(T.cx[i, j]), float(T.cy[i, j]), rng, 1e-4)   # along the coast
            else:
                a = contour_angle(float(T.gx[i, j]), float(T.gy[i, j]), rng)
            x, y = T.xy(i, j)
            src = int(P.town_src[i, j]) if not spec["water"] else -1
            out.append(dict(tag=tag, ij=(i, j), x=x, y=y, angle=a, level=lv, site=site, town_src=src))
    name_industries(T, P.towns, out)
    return out
