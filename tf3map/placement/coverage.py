"""Map coverage metrics, hill-region/islet service, and dead-zone resource fill."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import ndimage

from .config import (
    COVER_R,
    DEMAND_FILL_ISL,
    DX,
    FILL,
    GAP_GOAL,
    HILL_RULES,
    HILLS,
    ISLET_MAX,
    ISLET_SITE_KM2,
    ISLET_TYPES,
    MASS_KM2,
    MAX_FILL,
    PLAIN,
    WATER,
    ZONE_NAMES,
)
from .economy import INDUSTRIES
from .grid import Cell, dist_to, edt, log, window
from .industries import Placer, industry_list
from .terrain import Terrain

AddedEntry = tuple[str, Cell, str]
UsableFn = Callable[[Iterable[str]], list[str]]


def coverage(
    T: Terrain,
    towns: Sequence[Mapping[str, Any]],
    industries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Share of mainland land within ``COVER_R`` of a town or land industry, plus gap metrics."""
    pts = [t["ij"] for t in towns] + [it["ij"] for it in industries if not INDUSTRIES[it["tag"]]["water"]]
    d = dist_to(pts, T.h.shape)
    land = T.main & ~T.islands
    share = float((d[land] <= COVER_R).mean())
    k = int(np.argmax(np.where(land, d, -1)))
    per = {
        ZONE_NAMES[z]: float((d[land & (T.zone == z)] <= COVER_R).mean())
        for z in ZONE_NAMES if (land & (T.zone == z)).sum() > 200
    }
    return dict(share=share, gap=float(d.flat[k]), gap_ij=divmod(k, T.nc), per=per, d=d)


def fmt_cov(c: Mapping[str, Any]) -> str:
    """Format a coverage dict as a human-readable log summary."""
    per = ", ".join(f"{k} {v * 100:.0f}%" for k, v in c["per"].items())
    return (
        f"{c['share'] * 100:.1f}% of mainland land within {COVER_R / 1000:.1f} km of a town or industry, "
        f"largest gap {c['gap'] / 1000:.1f} km; by province: {per}"
    )


def resource_cells(industries: Sequence[Mapping[str, Any]]) -> list[Cell]:
    """Cells of hill-rule or plateau resource industries."""
    return [it["ij"] for it in industries if INDUSTRIES[it["tag"]]["rule"] in HILL_RULES or it["site"] == "plateau"]


def region_cover(
    T: Terrain,
    towns: Sequence[Mapping[str, Any]],
    industries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Per hill/range/mesa region: resource count, target count, and served share."""
    d = coverage(T, towns, industries)["d"]
    res = resource_cells(industries)
    out: list[dict[str, Any]] = []
    for r in T.regions:
        if "near" not in r:
            r["near"] = edt(r["mask"]) <= 400
        n = sum(bool(r["near"][c]) for c in res)
        out.append(dict(r=r, n=n, need=min(4, 1 + int(r["area"] / 15)), share=float((d[r["mask"]] <= COVER_R).mean())))
    return out


def fmt_regions(rc: Sequence[Mapping[str, Any]]) -> str:
    """Format ``region_cover`` entries as a concise semicolon-separated string."""
    return "; ".join(
        f"{ZONE_NAMES[x['r']['zone']]} {x['r']['area']:.0f} km^2: {x['n']} resource"
        f"{'s' if x['n'] != 1 else ''}, {x['share'] * 100:.0f}% served"
        for x in rc
    )


def islet_served(
    T: Terrain,
    isl: Mapping[str, Any],
    industries: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True if *isl* has an industry on it or a water industry within 1.5 km."""
    d = None
    for it in industries:
        if isl["mask"][it["ij"]]:
            return True
        if INDUSTRIES[it["tag"]]["water"]:
            d = edt(isl["mask"]) if d is None else d
            if d[it["ij"]] <= 1500:
                return True
    return False


def islet_sites(T: Terrain, P: Placer, usable: UsableFn, added: list[AddedEntry]) -> None:
    """Give islets/islands without a town or land industry ship-served or nearby water sites."""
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
    n = 0
    used: dict[str, int] = {}
    for isl in list(T.islets):
        m = isl["mask"]
        if any(m[p[:2]] for t, v in P.placed.items() if not INDUSTRIES[t]["water"] for p in v):
            continue
        if not T.islands[m].all():           # an islet bridged to a town's landmass: ship-served too
            T.islands |= m
            P.invalidate_landing()
        d = edt(m)
        on = 0
        for _ in range(1 + int(isl["km2"] // 10)):
            if n >= ISLET_MAX:
                return
            land = sorted(usable(ISLET_TYPES + ("farm", "livestock_farm", "clay_pit")), key=lambda t: used.get(t, 0))
            off = T.off | T.stand_in
            land += [t for t in ("quarry", "forest", "farm") if t not in land and t not in off]   # (stable order)
            fish = ["fishing_grounds"] if P.placed["fishing_grounds"] and not on else []
            if off and P.placed["oil_platform"] and not on:      # (an economy without the quarry: water work off it)
                fish.append("oil_platform")
            pad = [] if "quarry" in off else [("quarry", "island_pad")]
            got: str | None = None
            for t, rule in [(t, None) for t in land] + pad + [(t, None) for t in fish]:
                water = INDUSTRIES[t]["water"]
                if water and islet_served(T, isl, [dict(tag=q, ij=p[:2]) for q, v in P.placed.items() for p in v]):
                    break
                near = (
                    np.where(d <= 2000, np.exp(-(d / 1000) ** 2), 0.0)
                    if water
                    else np.where(m, np.clip(T.d_water / 220.0, 0.15, 1.0), 0.0)
                )
                P.rule_override = {t: rule} if rule else {}      # (a quarry on any dry pad, as a last resort)
                try:
                    done = P.place(t, 1, near=near, quiet=True, site="" if water else "island")
                finally:
                    P.rule_override = {}
                if done:
                    got = t
                    break
            if got is None:
                break
            c = P.placed[got][-1][:2]
            added.append((got, c, "islet"))
            water = INDUSTRIES[got]["water"]
            log(
                f"  {'island' if isl['km2'] >= MASS_KM2 else 'islet'} {isl['km2']:.1f} km^2 without a town: +{got} "
                f"{'off it' if water else 'on it'} at {T.xy(*c)}"
            )
            n += 1
            on += not water
            used[got] = used.get(got, 0) + 1
            if water:
                break


def _fill_archipelago_quarries(T: Terrain, P: Placer, added: list[AddedEntry]) -> None:
    """Place up to one quarry on a flat island of each karst archipelago."""
    for arch in T.archipelagos:
        if P.place("quarry", 1, near=arch["mask"].astype(float), quiet=True, site="island"):
            c = P.placed["quarry"][-1][:2]
            added.append(("quarry", c, "karst islands"))
            log(f"  karst islands ({arch['n']}): +quarry on an island at {T.xy(*c)}")


def _fill_region_pass(
    T: Terrain,
    P: Placer,
    towns: Sequence[Mapping[str, Any]],
    usable: UsableFn,
    added: list[AddedEntry],
    budget: int,
    pred: Callable[[Mapping[str, Any]], bool],
    cap: int,
) -> None:
    """Add hill resources to hill/range/mesa regions matching *pred*, worst first."""
    while len(added) < budget:
        inds = industry_list(T, P, np.random.default_rng(0), legacy_angles=True)
        rc = [
            x for x in region_cover(T, towns, inds) if pred(x) and not x["r"].get("done")
            and x["r"].get("added", 0) < cap
        ]
        if not rc:
            return
        x = min(rc, key=lambda x: (x["n"] - x["need"], x["share"]))
        r = x["r"]
        d = coverage(T, towns, industry_list(T, P, np.random.default_rng(0), legacy_angles=True))["d"]
        g = np.unravel_index(int(np.argmax(np.where(r["mask"], d, -1))), d.shape)
        dg = dist_to([(int(g[0]), int(g[1]))], T.h.shape)
        near = np.where(edt(r["mask"]) <= 300, np.exp(-(dg / 2500) ** 2), 0.0)
        ok = False
        for t in usable(FILL.get(r["zone"], FILL[HILLS])):
            if INDUSTRIES[t]["rule"] not in HILL_RULES:
                continue
            if P.place(t, 1, near=near, quiet=True):
                c = P.placed[t][-1][:2]
                added.append((t, c, ZONE_NAMES[r["zone"]]))
                log(
                    f"  {ZONE_NAMES[r['zone']]} region {r['area']:.0f} km^2 ({x['n']}/{x['need']} resources, "
                    f"{x['share'] * 100:.0f}% served): +{t} at {T.xy(*c)}"
                )
                ok = True
                break
        r["added"] = r.get("added", 0) + ok
        if not ok:
            r["done"] = True


def _fill_dead_zones(
    T: Terrain,
    P: Placer,
    towns: Sequence[Mapping[str, Any]],
    usable: UsableFn,
    added: list[AddedEntry],
    budget: int,
    dead_only: bool,
    gap_goal: float = GAP_GOAL,
) -> None:
    """Place province-appropriate raw resources in remaining dead zones > *gap_goal*."""
    tried = np.zeros(T.h.shape, bool)
    check_land = T.main & ~T.islands
    if gap_goal <= COVER_R and T.theme == "islands":
        check_land = check_land.copy()
        for isl in T.islets:
            check_land |= isl["mask"]
    max_iters = 2 * max(MAX_FILL, budget - len(added))
    for _ in range(max_iters):
        if len(added) >= budget:
            break
        d = np.where(
            check_land & ~tried,
            coverage(T, towns, industry_list(T, P, np.random.default_rng(0), legacy_angles=True))["d"],
            -1,
        )
        k = int(np.argmax(d))
        if d.flat[k] <= gap_goal:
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
                log(
                    f"  dead zone {d.flat[k] / 1000:.1f} km from anything ({ZONE_NAMES.get(z, '?')}): "
                    f"+{t} at {T.xy(*c)}"
                )
                ok = True
                break
        if not ok and dead_only:                 # no road reaches it from a town: ship-served from its shore
            P.ship_land = (dg <= 3000) & T.main & ~P.approach & ~T.wet
            P.invalidate_landing()
            try:
                for t in usable(FILL.get(z, FILL[PLAIN])):
                    if P.place(t, 1, near=near, quiet=True, site="island"):
                        c = P.placed[t][-1][:2]
                        added.append((t, c, ZONE_NAMES.get(z, "?")))
                        log(
                            f"  dead zone {d.flat[k] / 1000:.1f} km from anything ({ZONE_NAMES.get(z, '?')}), no road "
                            f"from a town: +{t} at {T.xy(*c)}, by ship from its shore"
                        )
                        ok = True
                        break
            finally:
                P.ship_land = None
                P.invalidate_landing()
            if not ok and P.placed["fishing_grounds"] and T.d_sea[g] <= 2000:   # a rocky headland: its fishing
                if P.place(
                    "fishing_grounds", 1, near=np.where(dg <= 2500, np.exp(-(dg / 1200) ** 2), 0.0), quiet=True,
                ):
                    c = P.placed["fishing_grounds"][-1][:2]
                    added.append(("fishing_grounds", c, ZONE_NAMES.get(z, "?")))
                    log(
                        f"  dead zone {d.flat[k] / 1000:.1f} km from anything ({ZONE_NAMES.get(z, '?')}), no land "
                        f"site: +fishing_grounds off it at {T.xy(*c)}"
                    )
                    sl, d2 = window(T.h.shape, *g, int(2000 / DX))
                    tried[sl] |= d2 <= 2000 ** 2     # (water industries do not count as cover: move on)
        if not ok:
            sl, d2 = window(T.h.shape, *g, int(2000 / DX))
            tried[sl] |= d2 <= 2000 ** 2


def fill_coverage(T: Terrain, P: Placer, towns: Sequence[Mapping[str, Any]]) -> list[AddedEntry]:
    """Ensure every archipelago, islet, hill/range/mesa region, and dead zone has a reason to visit."""
    added: list[AddedEntry] = []
    off = T.off | T.stand_in                 # (the economy's: none, or stand-ins only)
    consumers = {
        t for k, v in P.placed.items() if v or P.future and k not in off
        for g in INDUSTRIES[k]["needs"] for t in g
    }
    town_goods = {"farm", "livestock_farm"}

    def usable(ts: Iterable[str]) -> list[str]:
        return sorted(
            (t for t in ts if (t in consumers or t in town_goods) and t not in off),
            key=lambda t: len(P.placed[t]),
        )

    _fill_archipelago_quarries(T, P, added)
    islet_sites(T, P, usable, added)
    budget = MAX_FILL + len(T.archipelagos) + P.fill_extra
    if P.fill_cap is not None:
        budget = P.fill_cap
    dead_only = T.theme == "islands" and budget == 0      # islands, demand mode: empty hill areas still
    dead_cap = P.dead_fill_cap
    if dead_only:                                         # get a raw input of a chain on the map (step 3)
        budget = len(added) + (DEMAND_FILL_ISL if dead_cap is None else dead_cap)
    gap_goal = GAP_GOAL if P.gap_goal is None else P.gap_goal

    if not dead_only:
        _fill_region_pass(T, P, towns, usable, added, budget, lambda x: x["n"] < x["need"], 4)
    _fill_dead_zones(T, P, towns, usable, added, budget, dead_only, gap_goal=gap_goal)
    if not dead_only:
        _fill_region_pass(T, P, towns, usable, added, budget, lambda x: x["share"] < 0.8, 3)
    return added
