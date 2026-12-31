"""Chain route evaluation and cross-region supply-chain linking."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .economy import ECON_REQ, ECONOMY_HIDDEN, INDUSTRIES, TOWN_CARGOS, count_by_tag
from .grid import Cell, cdist, log
from .industries import Placer
from .regions import region_of
from .routing import Router
from .terrain import Terrain

SupplyFn = Callable[[dict[str, Any], str], float]
CrossLink = tuple[dict[str, Any], dict[str, Any], dict[str, Any]]


def chain_links(
    T: Terrain,
    R: Router,
    towns: Sequence[Mapping[str, Any]],
    industries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Nearest chain-route input for every processor group and producer for every town need."""
    by: dict[str, list[Mapping[str, Any]]] = {}
    for it in industries:
        by.setdefault(it["tag"], []).append(it)
    links: list[dict[str, Any]] = []

    def nearest(group: Sequence[str], c: Cell) -> dict[str, Any] | None:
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


def feed_links(
    T: Terrain,
    R: Router,
    industries: Sequence[Mapping[str, Any]],
    links: Sequence[Mapping[str, Any]],
    users: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Links from land inputs to their nearest processor when absent from *links*."""
    have = {(ln["src"], ln["dst_ij"]) for ln in links if ln["src"] is not None}
    out: list[dict[str, Any]] = []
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
            out.append(dict(
                kind="input", dst=u["tag"], dst_ij=u["ij"], grp=it["tag"], src=it["ij"], tag=it["tag"],
                L=float(L[u["ij"]]), D=D, ratio=float(L[u["ij"]]) / max(D, 1.0), feed=True,
            ))
    return out


def region_links(T: Terrain, links: Sequence[dict[str, Any]]) -> list[CrossLink]:
    """Chain links whose endpoints lie in two different land regions."""
    out: list[CrossLink] = []
    for ln in links:
        if ln["src"] is None or not np.isfinite(ln["L"]):
            continue
        a, b = region_of(T, ln["src"]), region_of(T, ln["dst_ij"])
        if a is not None and b is not None and a is not b:
            out.append((ln, a, b))
    return out


def cross_links(
    T: Terrain,
    R: Router,
    industries: Sequence[Mapping[str, Any]],
    links: Sequence[dict[str, Any]],
) -> list[CrossLink]:
    """Cross-region links from *links* plus ``feed_links`` of inputs in unlinked regions."""
    cross = region_links(T, links)
    linked = {r["id"] for _, a, b in cross for r in (a, b)}
    assert T.region is not None
    rest = [it for it in industries if int(T.region[it["ij"]]) not in linked]
    return cross + region_links(T, feed_links(T, R, rest, links, industries)) if rest else cross


def link_regions(
    T: Terrain,
    R: Router,
    P: Placer,
    towns: Sequence[dict[str, Any]],
    industries: Sequence[Mapping[str, Any]],
    economy: str,
    supply: SupplyFn,
    balanced: bool = False,
) -> bool:
    """Ensure every region worth a visit participates in at least one cross-region chain."""
    assert T.region is not None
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
            best: tuple[str, float, dict[str, Any], str] | None = None
            for t in on:
                for cat in ("ind", "com"):
                    for k, (lu, tier, src) in sorted(TOWN_CARGOS.items()):
                        if (
                            lu != cat or tier or src not in have or k not in ECON_REQ[economy]
                            or k in ECONOMY_HIDDEN[economy] or k == t["needs"].get(cat)
                        ):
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
                mates = [
                    u for u in towns if balanced and old and u is not t and u["needs"].get(cat) == k
                    and int(T.region[u["ij"]]) != r["id"]
                ]
                log(
                    f"  {r['name']}: {t['name']} needs {k} instead of {old or '-'} (made in another "
                    f"region, route {L / 1000:.1f} km)"
                )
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
            P.invalidate_landing()
            island = True
        feeds = sorted(
            {
                m for k in have for g in INDUSTRIES[k]["needs"] for m in g
                if not INDUSTRIES[m]["water"] and not INDUSTRIES[m]["needs"]
            },
            key=lambda m: len(P.placed[m]),
        )
        for m in feeds:
            if P.place(m, 1, near=r["mask"].astype(float), quiet=True, site="island" if island else ""):
                log(f"  {r['name']}: +{m} for a processor in another region, at {T.xy(*P.placed[m][-1][:2])}")
                added = True
                break
    return added
