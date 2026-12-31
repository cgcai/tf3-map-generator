"""Town starting cargo needs, regional resource specialisation, and demand scaling."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import CROSS_W, DX, EDGE_GAP, FIELD_RULES, HILLS, MESA, RANGE
from .economy import DEMAND_K, DEMAND_RAW, ECON_REQ, ECONOMY_HIDDEN, INDUSTRIES, TOWN_CARGOS
from .grid import edt, log
from .routing import Router
from .rules import RULES, zone_weight
from .terrain import Terrain

SupplyFn = Callable[[dict[str, Any], str], float]
AffinityFn = Callable[[dict[str, Any], str], float]


def count_town_needs(towns: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count starting cargo demands across all *towns*."""
    counts: dict[str, int] = {}
    for t in towns:
        for c in t.get("needs", {}).values():
            counts[c] = counts.get(c, 0) + 1
    return counts


def raw_potential(T: Terrain) -> dict[str, np.ndarray]:
    """Per raw type: distance (m) from every cell to the nearest site its terrain rule allows."""
    out: dict[str, np.ndarray] = {}
    for tag in sorted({t for groups in DEMAND_RAW.values() for g in groups for t in g}):
        spec = INDUSTRIES[tag]
        ok = np.isfinite(RULES[spec["rule"]](T, spec, 1)) & (T.d_edge >= EDGE_GAP)
        ok &= T.sea if spec["water"] else (T.main & (np.asarray(zone_weight(T, spec["rule"])) > 0))
        out[tag] = edt(ok) if ok.any() else np.full(T.h.shape, 1e9)
    return out


def specialise(T: Terrain, R: Router, towns: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Assign a home region per land raw resource to steer cross-region supply chains."""
    regs = [r for r in T.reg if r["worth"] or r["kind"] == "islets"]
    if len(regs) < 2:
        return {}
    assert T.region is not None
    nt = {r["id"]: sum(int(T.region[t["ij"]]) == r["id"] for t in towns) for r in regs}
    core = max(regs, key=lambda r: (nt[r["id"]], r["km2"]))["id"]
    hilly = (T.zone == HILLS) | (T.zone == RANGE) | (T.zone == MESA)
    isl = T.islands & (R.run(np.where(R.shore & T.islands, 0.0, np.inf), mode="road")[1] <= 3000)
    score: dict[tuple[str, int], float] = {}
    off = T.off | T.stand_in                 # (types the economy lacks or only stands in)
    types = [t for t in ("quarry", "forest", "oil_well", "clay_pit", "farm", "livestock_farm") if t not in off]
    for tag in types:
        spec = INDUSTRIES[tag]
        ok = (
            np.isfinite(RULES[spec["rule"]](T, spec, 1)) & (T.d_edge >= EDGE_GAP)
            & (np.asarray(zone_weight(T, spec["rule"])) > 0)
        )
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
    home: dict[str, int] = {}
    load: dict[int, int] = {}
    for tag in types:
        cs = [(f * 0.6 ** load.get(rid, 0), rid) for (t, rid), f in score.items() if t == tag]
        if cs:
            home[tag] = max(cs)[1]
            load[home[tag]] = load.get(home[tag], 0) + 1
    if home:
        log(
            "  specialisation (home region of the raw resources): "
            + ", ".join(f"{t} -> {T.reg[k - 1]['name']}" for t, k in home.items())
            + f"; core (imports) {T.reg[core - 1]['name']}"
        )
    return home


def demand_needs(
    T: Terrain,
    towns: Sequence[dict[str, Any]],
    rng: np.random.Generator,
    economy: str,
    home: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Legacy start-need assignment before placement, weighted by nearby raw potential."""
    dist = raw_potential(T)
    req = ECON_REQ[economy]
    count: dict[str, int] = {}
    for t in sorted(towns, key=lambda t: -sum(t["size"])):
        t["needs"] = {}
        for cat in ("com", "ind"):
            opts = [
                c for c, (k, tier, _) in sorted(TOWN_CARGOS.items())
                if k == cat and tier == 0 and c in req and c in DEMAND_RAW and c not in ECONOMY_HIDDEN[economy]
            ]
            if not opts:
                continue
            top = max([count.get(c, 0) for c in opts] + [0])
            w = []
            for c in opts:
                pot = min(
                    max(float(np.exp(-(max(0.0, dist[r][t["ij"]] - 1500.0) / 5000.0) ** 2)) for r in g)
                    for g in DEMAND_RAW[c]
                )
                bias = (
                    (1.6 if t["coastal"] else 0.5) if c == "fish"
                    else (0.8 if t["coastal"] else 1.3) if c == "vegetables"
                    else 1.0
                )
                if home and T.region is not None and any(
                    home.get(r) not in (None, int(T.region[t["ij"]])) for g in DEMAND_RAW[c] for r in g
                ):
                    pot, bias = max(pot, 0.8), bias * CROSS_W
                w.append(pot * bias * (1 + top - count.get(c, 0)) ** 2 * float(np.exp(rng.normal(0, 0.15))))
            c = opts[int(np.argmax(w))]
            if cat == "com" and t["kind"] in ("islands", "islet", "fishing") and "fish" in opts:
                c = "fish"
            count[c] = count.get(c, 0) + 1
            t["needs"][cat] = c
    return count


def reassign_needs(
    towns: Sequence[dict[str, Any]],
    have: set[str],
    economy: str,
    supply: SupplyFn,
    balanced: bool = False,
) -> dict[str, int]:
    """Reassign any town need whose producer failed to place to an available tier-0 cargo."""
    have_n = count_town_needs(towns)
    for t in towns:
        for cat, c in list(t["needs"].items()):
            if TOWN_CARGOS[c][2] in have:
                continue
            opts = [
                k for k, (lu, tier, src) in sorted(TOWN_CARGOS.items()) if lu == cat and tier == 0
                and src in have and k in ECON_REQ[economy] and k not in ECONOMY_HIDDEN[economy]
            ]
            new = (
                min(opts, key=lambda k: ((have_n.get(k, 0),) if balanced else ()) + (supply(t, TOWN_CARGOS[k][2]),))
                if opts else None
            )
            log(f"  {t['name']}: need {c} has no {TOWN_CARGOS[c][2]} on the map -> " + (new or "none"))
            have_n[c] -= 1
            if new:
                have_n[new] = have_n.get(new, 0) + 1
                t["needs"][cat] = new
            else:
                del t["needs"][cat]
    return count_town_needs(towns)


def demand_counts(
    need_count: Mapping[str, int],
    economy: str,
) -> tuple[dict[str, int], dict[str, list[tuple[str, float]]]]:
    """Scale industry counts from needed cargos via ``DEMAND_K * towns * weight``."""
    req = ECON_REQ[economy]
    w: dict[str, float] = {}
    chains: dict[str, list[tuple[str, float]]] = {}
    for c, n in need_count.items():
        chains[c] = []
        for t, f in req[c].items():
            w[t] = max(w.get(t, 0.0), DEMAND_K * n * f)
            chains[c].append((t, DEMAND_K * n * f))
    counts = {k: 0 for k in INDUSTRIES}
    for t, v in w.items():
        counts[t] = max(1, int(round(v)))
    return counts, chains


def town_needs(
    towns: Sequence[dict[str, Any]],
    placed_tags: set[str],
    rng: np.random.Generator,
    economy: str,
    supply: SupplyFn | None = None,
    spawnable: Callable[[str], bool] | None = None,
    cities_tier1: bool = False,
) -> dict[str, int]:
    """Legacy start-need draw after placement, weighted by supply route and balance damping."""
    count: dict[str, int] = {}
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
            w_arr = np.array(w) / sum(w)
            c = opts[int(rng.choice(len(opts), p=w_arr))]
            count[c] = count.get(c, 0) + 1
            t["needs"][cat] = c
    return count


def balance_needs(
    towns: Sequence[dict[str, Any]],
    economy: str,
    affinity: AffinityFn,
    avail: Callable[[str], bool] | None = None,
) -> dict[str, int]:
    """Balanced start needs (differing by at most 1 per cargo) maximizing summed log affinity."""
    hidden, req = ECONOMY_HIDDEN[economy], ECON_REQ[economy]
    for t in towns:
        t["needs"] = {}
    count: dict[str, int] = {}
    for cat in ("com", "ind"):
        opts = [
            c for c, (k, tier, _) in sorted(TOWN_CARGOS.items()) if k == cat and tier == 0 and c in req
            and c not in hidden and (avail is None or avail(c))
        ]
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


def demand_affinity(T: Terrain, home: Mapping[str, int] | None = None) -> AffinityFn:
    """Tie-breaker for ``balance_needs`` before placement based on raw supply potential."""
    dist = raw_potential(T)
    off = T.off | T.stand_in

    def aff(t: dict[str, Any], c: str) -> float:
        pot = 1.0
        for g in DEMAND_RAW[c]:
            g2 = [r for r in g if r not in off] or list(g)
            pot = min(pot, max(float(np.exp(-(max(0.0, dist[r][t["ij"]] - 1500.0) / 5000.0) ** 2)) for r in g2))
        bias = 1.0
        if c == "fish":
            bias = (3.0 if t["kind"] in ("islands", "islet", "fishing") else 1.6) if t["coastal"] else 0.5
        elif c == "vegetables":
            bias = 0.8 if t["coastal"] else 1.3
        if home and T.region is not None and any(
            home.get(r) not in (None, int(T.region[t["ij"]])) for g in DEMAND_RAW[c] for r in g
        ):
            pot, bias = max(pot, 0.8), bias * CROSS_W
        return 0.05 + pot * bias

    return aff


def supply_affinity(supply: SupplyFn) -> AffinityFn:
    """Tie-breaker for ``balance_needs`` after placement based on route length to producer."""
    def aff(t: dict[str, Any], c: str) -> float:
        p = 1.0
        if c == "fish":
            p *= 1.6 if t["coastal"] else 0.6
        elif c == "vegetables":
            p *= 0.7 if t["coastal"] else 1.4
        L = supply(t, TOWN_CARGOS[c][2])
        return p * (0.05 + float(np.exp(-(max(0.0, L - 3000.0) / 3000.0) ** 2)) if np.isfinite(L) else 0.01)

    return aff
