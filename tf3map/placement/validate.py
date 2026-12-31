"""4 m placement validation, summary tables, and diagnostic logging."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .chains import CrossLink, cross_links
from .config import (
    BRIDGE,
    CHAIN_FLAG,
    DX,
    HARBOUR_GAP,
    IND_GAP,
    MST_ROAD_FIELD_GAP,
    MST_ROAD_GAP,
    ROUTE,
    SITES,
    TOWN,
    ZONE_NAMES,
)
from .economy import (
    DEMAND_K,
    ECONOMY_HIDDEN,
    ECONOMY_IDLE,
    ECONOMY_LACKS,
    INDUSTRIES,
    TOWN_CARGOS,
    can_spawn,
    count_by_tag,
)
from .geometry import FIELD_PLOTS, FIELD_TAGS, field_plot_water_stats, wrap_pi
from .grid import dist_to, log
from .industries import town_gap
from .regions import region_of
from .routing import Router, mst_split
from .terrain import Terrain, site_check


def validate(
    T: Terrain,
    towns: Sequence[Mapping[str, Any]],
    industries: Sequence[Mapping[str, Any]],
    res: Sequence[Mapping[str, Any]],
    approach: np.ndarray | None,
    spawn_ok: bool = False,
    edges: Sequence[tuple[int, int]] = (),
    economy: str = "all",
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Validate towns, industries, spacing, economy rules, and street MST at 4 m resolution."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    warns: list[str] = []

    for it in industries:                    # only industries the editor map's economy has
        if it["tag"] in ECONOMY_LACKS[economy]:
            errors.append(f"{it['tag']} ({it['x']}, {it['y']}): not in the {economy} economy")
        elif it["tag"] in ECONOMY_IDLE[economy]:
            warns.append(f"{it['tag']} ({it['x']}, {it['y']}): nothing in the {economy} economy takes its cargo")
    hidden = ECONOMY_HIDDEN[economy]
    for t in towns:                          # exactly one commercial + one industrial need, cargo it knows
        nd = t.get("needs", {})
        if sorted(nd) != ["com", "ind"]:
            errors.append(
                f"town {t['name']} starts with {len(nd)} need(s) ({', '.join(nd.values()) or '-'}); "
                "the game gives 1 commercial + 1 industrial"
            )
        for cat, c in nd.items():
            if c not in TOWN_CARGOS or TOWN_CARGOS[c][0] != cat or c in hidden:
                errors.append(f"town {t['name']}: {cat} need {c} is not a {cat} cargo of the {economy} economy")
    for t in towns:
        st, bad = site_check(T, t["x"], t["y"], "town", t.get("check", ""))
        rows.append(dict(st, kind="town", level=0))
        errors += [f"town {t['name']} ({t['x']}, {t['y']}): {b}" for b in bad]
    for it in industries:
        st, bad = site_check(T, it["x"], it["y"], it["tag"], it["site"])
        if it["tag"] in FIELD_PLOTS:
            n_wet_f, n_strad_f = field_plot_water_stats(T, it["tag"], it["x"], it["y"], it["angle"])
            if n_strad_f > 0 or n_wet_f > 0:
                bad.append(f"{n_wet_f} TF3 field plot(s) touch water/surf ({n_strad_f} straddling shoreline)")
        kind = it["tag"] + (" plateau" if it["site"] == "plateau" else "")
        rows.append(dict(st, kind=kind, level=it["level"]))
        errors += [f"{kind} ({it['x']}, {it['y']}): {b}" for b in bad]
        if (
            not INDUSTRIES[it["tag"]]["water"] and it["site"] != "island" and approach is not None
            and not approach[it["ij"]]
        ):
            warns.append(
                f"{kind} ({it['x']}, {it['y']}): no road approach to a town within "
                f"{ROUTE['ratio']} x straight + {ROUTE['slack'] / 1000:.0f} km"
            )
    # spacing and chains
    for a in range(len(towns)):
        for b in range(a + 1, len(towns)):
            dd = math.dist((towns[a]["x"], towns[a]["y"]), (towns[b]["x"], towns[b]["y"]))
            vil = bool({"village", "village_r"} & {towns[a].get("check"), towns[b].get("check")})
            if dd < (TOWN["village"]["spacing"] if vil else TOWN["min_spacing"]) - DX:
                errors.append(f"towns {towns[a]['name']} and {towns[b]['name']} only {dd:.0f} m apart")
    mst_cells = [c for r in res if not r.get("sea") and r["ok"] for c in r["path"]]
    mst_d = dist_to(mst_cells, T.h.shape) if mst_cells else None
    for it in industries:
        for t in towns:
            dd = math.dist((it["x"], it["y"]), (t["x"], t["y"]))
            if dd < town_gap(t, it["tag"]) - 2 * DX:
                errors.append(f"{it['tag']} only {dd:.0f} m from {t['name']} (size {sum(t['size']) / 3:.1f})")
        if mst_d is not None and not INDUSTRIES[it["tag"]]["water"] and it["site"] != "island":
            dm = float(mst_d[it["ij"]])
            lim = MST_ROAD_FIELD_GAP if it["tag"] in FIELD_TAGS else MST_ROAD_GAP
            hard = 240.0 if it["tag"] in FIELD_TAGS else 160.0
            if dm < hard - DX:
                errors.append(f"{it['tag']} ({it['x']}, {it['y']}) only {dm:.0f} m from a passing town MST road")
            elif dm < lim - DX:
                warns.append(f"{it['tag']} ({it['x']}, {it['y']}) close ({dm:.0f} m) to a passing town MST road")
        if INDUSTRIES[it["tag"]]["water"] and T.harbours:
            if float(T.d_harbour[T.cell(it["x"], it["y"])]) < HARBOUR_GAP - DX:
                errors.append(f"{it['tag']} ({it['x']}, {it['y']}) in the deep harbour basin")
    for a in range(len(industries)):
        for b in range(a + 1, len(industries)):
            A, B = industries[a], industries[b]
            if (
                T.theme == "islands" and "island" in (A["site"], B["site"])
                and INDUSTRIES[A["tag"]]["water"] != INDUSTRIES[B["tag"]]["water"]
            ):
                continue                     # an islet's site and fishing grounds off it (as Placer.excluded)
            if math.dist((A["x"], A["y"]), (B["x"], B["y"])) < IND_GAP - DX:
                errors.append(f"{A['tag']} and {B['tag']} closer than {IND_GAP:.0f} m")
    have = set(count_by_tag(industries))
    for tag in sorted(have):
        for g in INDUSTRIES[tag]["needs"]:
            if not have & set(g):
                errors.append(f"{tag} placed without any of {g}")
    for t in towns:
        for c in t["needs"].values():
            src = TOWN_CARGOS[c][2]
            if src not in have and not (spawn_ok and can_spawn(src, have)):
                errors.append(f"town {t['name']} needs {c} but no {src} is placed (or can spawn)")
            if TOWN_CARGOS[c][1] > 1 or (TOWN_CARGOS[c][1] == 1 and sum(t["size"]) / 3 < 1.8):
                errors.append(
                    f"town {t['name']} (size {sum(t['size']) / 3:.1f}) starts with tier-"
                    f"{TOWN_CARGOS[c][1]} need {c}"
                )
    for r in res:
        if not r["ok"] and not r.get("sea"):
            errors.append("street MST edge fails: " + "; ".join(r["why"]))
        elif T.ridges is not None and r.get("ridge") and not r.get("by_design"):
            errors.append("street MST edge the editor cannot build: " + "; ".join(r["why"]))
    split = mst_split(T, [t["ij"] for t in towns], res, edges)
    if split:
        errors.append(
            f"{split} extra part(s) in the street network: a landmass's (or ridge side's) towns are not "
            "connected by passing edges"
        )
    return rows, errors, warns


def summary(
    rows: Sequence[Mapping[str, Any]],
    towns: Sequence[Mapping[str, Any]],
    industries: Sequence[Mapping[str, Any]],
) -> None:
    """Print per-type elevation, footprint slope, roughness, and distance summary table."""
    log(
        f"\n{'type':<24}{'n':>3}  {'elev m min/mean/max':>21}  {'fp slope % mean/max':>20}"
        f"  {'rough':>5}  {'d sea km':>11}  {'d town km':>9}  {'relax':>5}  {'rise m':>6}"
    )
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
            pts = np.array(
                [(it["x"], it["y"]) for it in industries
                 if it["tag"] == k.split()[0] and (it["site"] == "plateau") == pl],
                float,
            )
            dmin = np.sqrt(((pts[:, None] - tpos[None]) ** 2).sum(-1)).min(1) / 1000
            dt = f"{dmin.min():.1f}-{dmin.max():.1f}"
        lv = max(r["level"] for r in R)
        rise = f"{np.mean([r['rise'] for r in R]):.0f}" if k.endswith(" plateau") else "-"
        log(
            f"{k:<24}{len(R):>3}  {h.min():>7.1f}/{h.mean():>6.1f}/{h.max():>6.1f}  "
            f"{s.mean():>13.1f}/{s.max():>5.1f}  {ro.mean():>5.2f}  {ds.min():>5.2f}-{ds.max():<5.2f}  {dt:>9}"
            f"  {lv:>5}  {rise:>6}"
        )


def nn_stats(towns: Sequence[Mapping[str, Any]]) -> str:
    """Format minimum and mean nearest-neighbour distance between *towns*."""
    P = np.array([(t["x"], t["y"]) for t in towns], float)
    if len(P) < 2:
        return "-"
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(D, np.inf)
    nn = D.min(1)
    return f"nearest-neighbour distance min {nn.min():.0f} m, mean {nn.mean():.0f} m"


def log_towns(T: Terrain, towns: Sequence[Mapping[str, Any]]) -> None:
    """Log the town table sorted by descending total size."""
    w = max([11] + [len(t["name"]) + 1 for t in towns])
    v = max([19] + [len(SITES[t["kind"]][0]) + 1 for t in towns])
    log(
        f"\n{'town':<{w}}{'site type':<{v}}{'size':>5}  {'h m':>5}  {'sea km':>6}  {'province':<8}  "
        f"{'needs (com + ind)':<20}  why"
    )
    for t in sorted(towns, key=lambda t: -sum(t["size"])):
        needs = " + ".join(t.get("needs", {}).values())
        log(
            f"{t['name']:<{w}}{SITES[t['kind']][0]:<{v}}{sum(t['size']) / 3:>5.1f}  {T.h[t['ij']]:>5.0f}  "
            f"{T.d_sea[t['ij']] / 1000:>6.1f}  {ZONE_NAMES.get(int(T.zone[t['ij']]), '-'):<8}  {needs:<20}  "
            f"{t['note']}"
        )


def log_demand(
    need_count: Mapping[str, int],
    chains: Mapping[str, Sequence[tuple[str, float]]],
    counts: Mapping[str, int],
) -> None:
    """Log demand-mode cargo needs and scaled industry counts."""
    log(
        "demand (game: industries from the towns' cargo needs; count = DEMAND_K x towns x cargoRequiredIndustries "
        f"weight, K = {DEMAND_K}, a shared type counted once):"
    )
    for c, n in sorted(need_count.items(), key=lambda kv: -kv[1]):
        log(f"  {c:<11} {n:>2} towns -> " + ", ".join(f"{t} {v:.2f}" for t, v in chains[c]))
    log("  industries: " + ", ".join(f"{t} {v}" for t, v in counts.items() if v) + f" = {sum(counts.values())}")


def log_names(industries: Sequence[Mapping[str, Any]]) -> None:
    """Log suggested industry names, coordinates, and street-entrance azimuths."""
    log(
        "\nindustry names: map_editor.tl's Industry record has no name field (position, angle, onWater, fileName, "
        "tag) and Import calls makeIndustries() BEFORE makeTowns() (map_editor.tl L1901/L1905). On a fresh map, "
        "click Import ONCE, wait for it to finish, then click Import a SECOND time (Keep Towns=No, Keep "
        "Industries=No) so industries spawn after the imported towns exist and inherit '<nearest town> <type>'. "
        "Suggested names & street-entrance azimuths:"
    )
    for it in industries:
        a = float(it["angle"])
        if INDUSTRIES[it["tag"]]["water"]:
            dir_s = f"ang {math.degrees(a):+6.1f}d (water)"
        else:
            out_d = math.degrees(wrap_pi(a - math.pi / 2.0))
            dir_s = f"ang {math.degrees(a):+6.1f}d, road out {out_d:+6.1f}d"
        log(f"  {it.get('name', it['tag']):<34} {it['tag']:<17} ({it['x']}, {it['y']})  {dir_s}")


def log_mst(
    towns: Sequence[Mapping[str, Any]],
    edges: Sequence[tuple[int, int]],
    res: Sequence[Mapping[str, Any]],
) -> None:
    """Log the Euclidean street MST edge checks and sea/ridge links."""
    log(
        f"\nstreet connections (editor: Euclidean MST of the towns, Prim): {len(edges)} edges; checks: road route "
        f"<= {ROUTE['ratio']} x straight + {ROUTE['slack'] / 1000:.0f} km (grade <= {ROUTE['grade'] * 100:.0f} %, "
        f"bridges <= {ROUTE['bridge']:.0f} m); with > {ROUTE['water_run']:.0f} m of water on the straight line the "
        f"road must stay within x{ROUTE['detour']} + 200 m (a short bridge near the line)"
    )
    w = max([10] + [len(t["name"]) for t in towns])
    road = [(e, r) for e, r in zip(edges, res) if not r.get("sea")]
    for (a, b), r in road:
        st = "ok" if r["ok"] else "FAIL: " + "; ".join(r["why"])
        if r["ok"] and r.get("round"):
            st += " (water on the line, land route round it (unverified in the editor))"
        elif r["ok"] and r["warn"]:
            st += (
                " (water on the line, bridged close by)" if r["water"] > ROUTE["water_run"]
                else " (low banks < 2 m at a crossing)"
            )
        log(
            f"  {towns[a]['name']:>{w}} - {towns[b]['name']:<{w}} {r['D'] / 1000:5.2f} km, water run "
            f"{r['water']:4.0f} m, route {r['L'] / 1000:5.2f} km (x{r['ratio']:.2f})"
            + (f", bridge {r['bridge']:.0f} m" if r["bridge"] else "") + f"  {st}"
        )
    ok = sum(r["ok"] for _, r in road)
    if road:
        log(
            f"  {ok}/{len(road)} {'road ' if len(road) < len(res) else ''}edges pass; longest water run "
            f"{max(r['water'] for _, r in road):.0f} m, route ratio max {max(r['ratio'] for _, r in road):.2f}"
        )
    sea = [(e, r) for e, r in zip(edges, res) if r.get("sea")]
    if sea:
        log(
            "  sea / ridge links (towns on different landmasses, or on two sides of a ridge no road crosses: "
            "the editor finds no road and skips the edge, 'NOT connected'; ships and ferries, or the player's "
            f"pass road / tunnel, serve them): {len(sea)}"
        )
        for (a, b), r in sea:
            log(
                f"  {towns[a]['name']:>{w}} ~ {towns[b]['name']:<{w}} {r['D'] / 1000:5.2f} km, "
                + (
                    (f"across the ridge, road {r['L'] / 1000:.1f} km (x{r['ratio']:.1f})" if np.isfinite(r["L"])
                     else "across the ridge, no road") + (" - ridge link (by design)" if r.get("by_design") else "")
                    if r.get("ridge") else f"{r['water']:4.0f} m of sea on the line"
                )
            )


def log_masses(
    T: Terrain,
    towns: Sequence[Mapping[str, Any]],
    res: Sequence[Mapping[str, Any]],
    edges: Sequence[tuple[int, int]],
) -> None:
    """Log towns per landmass and whether each landmass's towns are connected."""
    if len({int(T.mass_lab[t["ij"]]) for t in towns}) < 2 and len(T.masses) < 2:
        return
    split = mst_split(T, [t["ij"] for t in towns], res, edges)
    log(
        f"\nlandmasses (land joined by bridges <= {BRIDGE:.0f} m): {len(T.masses)} with towns; "
        + (
            "each landmass's towns connected by its own street edges" if not split
            else f"{split} extra network part(s) - a landmass's (or ridge side's) towns are split"
        )
    )
    for k, ms in sorted(T.masses.items(), key=lambda kv: -kv[1]["km2"]):
        on = [t for t in towns if T.mass_lab[t["ij"]] == k]
        log(f"  {ms['kind']:<6} {ms['km2']:6.1f} km^2: {len(on):>2} towns ({', '.join(t['name'] for t in on)})")
    rest = ~T.wet & ~T.main
    log(f"  island land without towns: {rest.sum() * DX * DX / 1e6:.1f} km^2")


def log_links(links: Sequence[Mapping[str, Any]]) -> None:
    """Log chain route distances and detour ratios."""
    log(
        "\nchain links (route over the terrain: road grade <= 10 %, short bridges, range and hills dearer, "
        f"ship + landing for water inputs and between landmasses; ratio > {CHAIN_FLAG} flagged)"
    )
    for ln in links:
        flag = "  <-- RATIO" if ln["ratio"] > CHAIN_FLAG else ""
        if ln["src"] is None:
            log(f"  {ln['dst']:<18} <- {ln['grp']:<28} NO ROUTE{flag}")
            continue
        log(
            f"  {ln['dst']:<18} <- {ln['tag'] if ln['kind'] == 'input' else ln['grp'] + ' (' + ln['tag'] + ')':<28}"
            f" route {ln['L'] / 1000:5.1f} km, straight {ln['D'] / 1000:5.1f} km, ratio {ln['ratio']:4.2f}{flag}"
            + ("  (by ship from another landmass)" if ln.get("ship") else "")
        )
    inp = [ln for ln in links if ln["kind"] == "input" and ln["src"] is not None]
    if inp:
        Ls = np.array([ln["L"] for ln in inp]) / 1000
        log(
            f"  input links: {len(inp)}, route {Ls.min():.1f}-{np.median(Ls):.1f}-{Ls.max():.1f} km (min-median-max), "
            f"{sum(ln['ratio'] > CHAIN_FLAG for ln in inp)} flagged"
        )


def log_interaction(
    T: Terrain,
    R: Router,
    towns: Sequence[Mapping[str, Any]],
    industries: Sequence[Mapping[str, Any]],
    links: Sequence[dict[str, Any]],
) -> list[CrossLink]:
    """Log interaction regions, every cross-region link, and unlinked regions."""
    assert T.region is not None
    cross = cross_links(T, R, industries, links)
    log(
        f"\ninteraction regions ({len(T.reg)}): " + "; ".join(
            f"{r['name']} {r['km2']:.0f} km^2, {sum(int(T.region[t['ij']]) == r['id'] for t in towns)} towns, "
            f"{sum(int(T.region[it['ij']]) == r['id'] for it in industries)} industries"
            for r in T.reg
        )
    )
    for ln, a, b in cross:
        if a["mass"] != b["mass"] or not a["mass"]:
            how = "by ship"
        else:                                # same landmass, two sides of the ridge: the road over or round it
            rt = R.route(ln["src"], ln["dst_ij"])
            hm = max((float(T.h[c]) for c in rt["path"]), default=0.0)
            sealed = (T.ridges or {}).get(int(a["mass"]), {}).get("level", 9) <= 1
            how = (
                ("by ship round the island (or a tunnel)" if sealed else "no road (ship or tunnel)")
                if not np.isfinite(rt["length"]) else
                f"over the pass ({hm:.0f} m)" if hm >= max(120.0, 0.5 * a["crest"]) else "round the ridge"
            )
        what = f"{ln['tag']} -> {ln['dst']}" if ln["kind"] == "input" else f"{ln['grp']} ({ln['tag']}) -> {ln['dst']}"
        log(f"  {a['name']:>24} -> {b['name']:<24} {what:<40} {how}, route {ln['L'] / 1000:.1f} km")
        ln["cross"] = how
    sea = sum(ln["src"] is not None and region_of(T, ln["src"]) is None for ln in links)
    linked = {r["id"] for _, a, b in cross for r in (a, b)}
    left = [r["name"] for r in T.reg if r["worth"] and r["id"] not in linked]
    log(
        f"  {len(cross)} cross-region links, {sea} from offshore industries; "
        + (f"regions without a cross-region link: {', '.join(left)}" if left else "every region has one")
    )
    return cross
