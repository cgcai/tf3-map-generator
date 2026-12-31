"""CLI entry point for geography-driven town and industry placement."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tf3map.common import PX_FINE
from tf3map.themes import THEMES

from .chains import chain_links, link_regions
from .config import (
    COVER_R,
    DEMAND_FILL_ISL,
    DX,
    EXTRA,
    GAP_GOAL,
    ISLET_SITE_KM2,
    SITES,
    THEME_SPACING,
    THEME_TARGET,
    TOWN,
    ZONE_NAMES,
)
from .coverage import coverage, fill_coverage, fmt_cov, fmt_regions, islet_served, region_cover
from .economy import (
    ECONOMY_FALLBACK,
    ECONOMY_HIDDEN,
    ECONOMY_IDLE,
    ECONOMY_LACKS,
    INDUSTRIES,
    RAW,
    SET_COUNTS,
    STARTER,
    TOWN_CARGOS,
    can_spawn,
    count_by_tag,
)
from .grading import grade_sites
from .grid import log
from .industries import Placer, industry_list, make_room, place_industries, reserve_plateaus
from .lua_io import lua_text, read_lua
from .needs import (
    balance_needs,
    count_town_needs,
    demand_affinity,
    demand_counts,
    demand_needs,
    reassign_needs,
    specialise,
    supply_affinity,
    town_needs,
)
from .preview import render
from .regions import make_regions
from .routing import Router, mst_checks
from .terrain import Terrain
from .towns import TownPicker, extra_sites, find_sites, label_island_towns, make_towns
from .validate import (
    log_demand,
    log_interaction,
    log_links,
    log_masses,
    log_mst,
    log_names,
    log_towns,
    nn_stats,
    summary,
    validate,
)

CLI_DESCRIPTION = (
    "Towns and industries sited by geography for a generated TF3 map, written as a Map Editor "
    '"towns_industries" import file (the same Lua format as the editor\'s own export).'
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``place_towns_industries``."""
    ap = argparse.ArgumentParser(description=CLI_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="map prefix, e.g. out/test/gemini_s19")
    ap.add_argument(
        "--towns", type=int,
        help="number of towns, a cap (default: the game's default for the map size, "
             "floor(0.4 * floor(0.2 * km^2)): Large 16, Very Large 21)",
    )
    ap.add_argument(
        "--target", type=int,
        help="settlements to aim for (<= --towns): after the town sites, the best extra logical villages "
             "(coastal fishing, valley-mouth, plain, upland) up to this, never filler (default: islands theme 13, "
             "accepting 11-14; other themes none - towns at their sites up to --towns)",
    )
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="output prefix (default: the --map prefix)")
    ap.add_argument(
        "--count", nargs="*", default=[], metavar="TAG=N",
        help="industry counts, e.g. --count farm=4 iron_ore_mine=1 coal_mine=1 steel_mill=1; "
             "tags: " + ", ".join(INDUSTRIES),
    )
    ap.add_argument(
        "--economy", choices=sorted(ECONOMY_HIDDEN),
        help="economy of the editor map: only its industries are placed and town needs use only cargo it knows "
             "(default by theme: islands tropic - the climate's own economy, no brewery, brickworks, cement plant, "
             "clay pit, paper mill, printing; oil well / sand pit only where no oil platform / sand dredger site "
             "exists; no quarry (nothing takes stone) - ria coast all: the editor map is created with All industries)",
    )
    ap.add_argument(
        "--needs", choices=("balanced", "legacy"),
        help="town start needs: balanced (default; as the game hands them out: 1 commercial + 1 industrial tier-0 "
             "cargo per town, the towns per cargo differing by at most one, supply near the town only breaking ties) "
             "or legacy (the ria-coast default: weighted draw by supply, balance damping)",
    )
    ap.add_argument(
        "--industries", choices=("demand", "raw", "starter", "all"), default="demand",
        help="which industries to place (default demand: as the game does - the chains of the towns' starting needs, "
             "in the game's counts, nothing else. raw: the primary resources only; the game spawns the processors "
             "during play. starter: raw + saw mill, refinery, brickworks, cement plant. all: every chain)",
    )
    ap.add_argument("--all-industries", action="store_true", help="same as --industries all")
    ap.add_argument(
        "--gap-goal", type=float, default=None,
        help=f"fill dead zones until no served land is farther than this (m, default {GAP_GOAL:.0f}; "
             f"set <= {COVER_R:.0f} to eliminate all red dead zones)",
    )
    ap.add_argument(
        "--fill-cap", type=int, default=None,
        help=f"max extra dead-zone fill industries on islands in demand mode (default {DEMAND_FILL_ISL})",
    )
    ap.add_argument(
        "--grade", action="store_true",
        help="realistically grade steep industry pads (including zero-skirt forests) and steep town "
             "spurs on the 4 m heightmap to prevent 90-degree vertical cliffs, writing "
             "<out>_heightmap.png and <out>_preview.png",
    )
    ap.add_argument(
        "--legacy-angles", action="store_true",
        help="use legacy contour_angle() industry rotation instead of TF3 road-entrance orientation",
    )
    ap.add_argument("--check", metavar="LUA", help="evaluate an existing towns_industries file instead")
    ap.add_argument("--debug", action="store_true", help="draw all candidate town sites")
    ap.add_argument("--summary-json", metavar="PATH", help="write a compact JSON placement summary to PATH")
    return ap


def _parse_count_overrides(items: Sequence[str]) -> dict[str, int]:
    """Validate and parse ``TAG=N`` industry count overrides."""
    parsed: dict[str, int] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"invalid --count '{item}': expected TAG=N")
        k, raw = item.split("=", 1)
        if k not in INDUSTRIES:
            raise SystemExit(f"unknown industry '{k}'; known: {', '.join(INDUSTRIES)}")
        try:
            n = int(raw)
        except ValueError as exc:
            raise SystemExit(f"invalid count '{raw}' for '{k}': expected a non-negative integer") from exc
        if n < 0:
            raise SystemExit(f"invalid count '{raw}' for '{k}': expected a non-negative integer")
        parsed[k] = n
    return parsed


def run_check(
    T: Terrain,
    R: Router,
    args: argparse.Namespace,
    out: str,
    interact: bool,
    rng: np.random.Generator,
    t0: float,
) -> None:
    """Evaluate an existing ``towns_industries.lua`` file and render a check preview PNG."""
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
    bad = [
        it for it in industries if not INDUSTRIES[it["tag"]]["water"] and it["site"] != "island"
        and not P.approach[it["ij"]]
    ]
    log(
        f"industries without a road approach to a town: {len(bad)}"
        + "".join(f"\n  {it['tag']} ({it['x']:.0f}, {it['y']:.0f})" for it in bad)
    )
    png = f"{out}_check.png"
    render(T, towns, industries, png, f"{Path(args.check).name} (check)", edges, res, links, cov, cross=cross)
    log(f"written: {png}  [{time.monotonic() - t0:.1f} s]")


def _apply_economy_filters(
    counts: dict[str, int],
    T: Terrain,
    economy: str,
    *,
    log_skipped: bool = False,
) -> None:
    """Zero industries outside *economy* and remap stand-ins to their primary industry."""
    for k in sorted(T.off):
        if counts.get(k):
            if log_skipped:
                log(
                    f"  {k}: not placed - not in the {economy} economy" if k in ECONOMY_LACKS[economy]
                    else f"  {k}: not placed - nothing in the {economy} economy takes its cargo"
                )
            counts[k] = 0
    for k, fb in T.fallback.items():         # a stand-in asked for: the primary instead (stand-ins only where it fails)
        if counts.get(fb):
            counts[k], counts[fb] = counts[k] + counts[fb], 0


def _write_summary_json(
    path: str,
    *,
    towns: Sequence[Mapping[str, Any]],
    n_towns: int,
    industries: Sequence[Mapping[str, Any]],
    res: Sequence[Mapping[str, Any]],
    industry_set_str: str,
    town_needs_str: str,
    economy: str,
    balanced: bool,
) -> None:
    """Write structured placement summary JSON for downstream tooling (e.g. ``package_map.py``)."""
    road = [r for r in res if not r.get("sea")]
    road_ok = sum(bool(r["ok"]) for r in road)
    road_total = len(road)
    n_sea_total = sum(bool(r.get("sea")) for r in res)
    n_ridge = sum(bool(r.get("ridge")) for r in res)
    n_sea = n_sea_total - n_ridge
    sea_label = f"{n_sea_total} sea {'link' if n_sea_total == 1 else 'links'} (ships)"
    if road_total:
        street_mst: str | None = f"{road_ok}/{road_total} edges buildable" + (f" + {sea_label}" if n_sea_total else "")
    elif n_sea_total:
        street_mst = sea_label
    else:
        street_mst = None
    payload = {
        "towns": len(towns),
        "towns_cap": n_towns,
        "industries": len(industries),
        "street_mst": street_mst,
        "road_edges_ok": road_ok,
        "road_edges_total": road_total,
        "sea_links": n_sea,
        "ridge_links": n_ridge,
        "industry_set": industry_set_str,
        "industry_counts": count_by_tag(industries),
        "town_needs": town_needs_str,
        "economy": economy,
        "needs_mode": "balanced" if balanced else "legacy",
    }
    p = Path(path)
    if p.parent and str(p.parent) != ".":
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def run_place(
    T: Terrain,
    R: Router,
    args: argparse.Namespace,
    out: str,
    mode: str,
    counts: dict[str, int],
    user_counts: Mapping[str, int],
    economy: str,
    balanced: bool,
    interact: bool,
    rng: np.random.Generator,
    t0: float,
) -> None:
    """Run full town & industry placement, validation, Lua/PNG output, and optional summary JSON."""
    n_towns = args.towns if args.towns is not None else int(TOWN["share"] * int(TOWN["density"] * T.km2))
    tgt = (args.target, args.target, args.target) if args.target is not None else THEME_TARGET.get(T.theme)
    if tgt:
        tgt = (min(tgt[0], n_towns), min(tgt[1], n_towns), min(tgt[2], n_towns))
    log(
        f"  towns: {n_towns}" + (
            "" if args.towns is not None
            else f" (game default for {T.km2:.0f} km^2: floor(0.4 * floor(0.2 * km^2)))"
        )
        + (f" at most; aiming for {tgt[0]} settlements (accepted {tgt[1]}-{tgt[2]})" if tgt else "")
    )
    reserved = reserve_plateaus(T, counts, rng) if mode != "demand" else {}
    sites = find_sites(T, R, rng)
    kinds: dict[str, int] = {}
    for s in sites:
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    log(
        "  candidate town sites: " + ", ".join(f"{SITES[k][0]} {v}" for k, v in kinds.items())
        + f"; passes {len(T.passes)}  [{time.monotonic() - t0:.1f} s]"
    )
    picker = TownPicker(T, R, sites, [p[:2] for v in reserved.values() for p in v])
    picker.choose(tgt[0] if tgt else n_towns)
    n_geo = len(picker.chosen)
    if tgt:                              # the best extra logical villages up to the target, no filler
        cands = extra_sites(
            T, [s_["ij"] for s_ in picker.chosen],
            THEME_SPACING.get(T.theme, {}).get("extra", (EXTRA["spacing"],))[0],
        )
        kinds = {}
        for s_ in cands:
            kinds[s_["kind"]] = kinds.get(s_["kind"], 0) + 1
        log(
            "  extra village candidates (quality >= "
            f"{EXTRA['q_min']}): " + (", ".join(f"{SITES[k][0]} {v}" for k, v in kinds.items()) or "none")
        )
        for s_ in picker.extras(cands, tgt[0], n_towns, tgt[2]):
            log(f"  + {SITES[s_['kind']][0]}: {s_['note']}")
        if len(picker.chosen) < tgt[1]:
            left: dict[str, int] = {}
            for s_ in cands:
                if s_ not in picker.chosen:
                    left[s_["kind"]] = left.get(s_["kind"], 0) + 1
            log(
                f"  towns: only {len(picker.chosen)} settlements (target {tgt[0]}, accepted {tgt[1]}-{tgt[2]}): "
                f"the logical sites ran out - town sites {n_geo}; extra village candidates left unused (spacing "
                "or a failing street edge): " + (", ".join(f"{SITES[k][0]} {v}" for k, v in left.items()) or "none")
            )
    else:
        picker.gap_fill(n_towns, (), 1300.0)
    label_island_towns(T, picker.chosen)
    for g in T.keep_masses({int(T.mass_lab[s["ij"]]) for s in picker.chosen}):
        log(f"  {g['kind']} landmass {g['km2']:.1f} km^2 got no town: island land (ship-served sites)")
    towns, _names = make_towns(T, picker.chosen, rng)
    log(
        f"towns: {n_geo} at geographic sites + {len(towns) - n_geo} "
        + (
            "extra villages (target)" if tgt
            else "upland villages (valley heads, shelves; >= 2.5 km from towns)" if T.theme == "islands"
            else "small towns on land still free (gap fill)"
        )
        + f"; {nn_stats(towns)}  [{time.monotonic() - t0:.1f} s]"
    )
    home = specialise(T, R, towns) if interact else None
    if mode == "demand":
        need_count = (
            balance_needs(towns, economy, demand_affinity(T, home)) if balanced
            else demand_needs(T, towns, rng, economy, home)
        )
        counts, chains = demand_counts(need_count, economy)
        counts.update(user_counts)
        _apply_economy_filters(counts, T, economy, log_skipped=False)
        log_demand(need_count, chains, counts)
        reserved = reserve_plateaus(T, counts, rng, towns)
    industry_set_str = (
        ", ".join(f"{k} {v}" for k, v in counts.items() if v)
        + ("" if mode in ("all", "demand") else "; processors are left to the game's spawning")
    )
    log(f"industries: {mode} set - {industry_set_str}")
    P = place_industries(
        T, R, towns, counts, rng, reserved, future=mode not in ("all", "demand"),
        fixed=mode == "demand", home=home,
    )
    if mode == "demand":                 # nothing beyond the game's counts
        P.fill_cap = 0
    if args.gap_goal is not None:
        P.gap_goal = args.gap_goal
    if args.fill_cap is not None:
        P.dead_fill_cap = args.fill_cap
    towns = make_room(T, picker, P, towns, counts)
    picker.report(n_towns)
    edges, res = picker.result()
    log(f"towns: {len(towns)}; {nn_stats(towns)}  [{time.monotonic() - t0:.1f} s]")
    # Kept before fill_coverage() so rng draws for water/flat industry angles match the canonical stream.
    industries = industry_list(T, P, rng, R=R, legacy_angles=args.legacy_angles)
    cov0 = coverage(T, towns, industries)
    log(
        f"coverage before the fill: {fmt_cov(cov0)}\n  hill regions: {fmt_regions(region_cover(T, towns, industries))}"
        f"  [{time.monotonic() - t0:.1f} s]"
    )
    fill_coverage(T, P, towns)
    industries = industry_list(T, P, rng, R=R, legacy_angles=args.legacy_angles)
    cov = coverage(T, towns, industries)
    log(
        f"coverage after: {fmt_cov(cov)}\n  hill regions: {fmt_regions(region_cover(T, towns, industries))}"
        f"  [{time.monotonic() - t0:.1f} s]"
    )

    def supply(t: dict[str, Any], tag: str) -> float:
        land = [it["ij"] for it in industries if it["tag"] == tag and not INDUSTRIES[tag]["water"]]
        water = [it["ij"] for it in industries if it["tag"] == tag and INDUSTRIES[tag]["water"]]
        return float(R.chain_field(land, water)[1][t["ij"]])

    have = set(count_by_tag(industries))

    def supply_or_inputs(t: dict[str, Any], tag: str) -> float:
        if tag in have:
            return supply(t, tag)
        return max(
            (supply(t, k) for g in INDUSTRIES[tag]["needs"] for k in g if k in have),  # inputs of a future plant
            default=float("inf"),
        )

    if mode != "demand" and balanced:
        spawnable = None if mode == "all" else (lambda tag: can_spawn(tag, have))
        need_count = balance_needs(
            towns, economy, supply_affinity(supply_or_inputs),
            lambda c: TOWN_CARGOS[c][2] in have or (spawnable is not None and spawnable(TOWN_CARGOS[c][2])),
        )
    elif mode != "demand":
        need_count = town_needs(
            towns, have, rng, economy, supply_or_inputs,
            None if mode == "all" else (lambda tag: can_spawn(tag, have)), mode == "all",
        )
    else:
        need_count = reassign_needs(towns, have, economy, supply, balanced)
    if interact:                         # every region in a chain with another one
        if link_regions(T, R, P, towns, industries, economy, supply, balanced):
            industries = industry_list(T, P, rng, R=R, legacy_angles=args.legacy_angles)
            have = set(count_by_tag(industries))
            cov = coverage(T, towns, industries)
        need_count = count_town_needs(towns)
    waiting = sorted({TOWN_CARGOS[c][2] for t in towns for c in t["needs"].values() if TOWN_CARGOS[c][2] not in have})
    town_needs_str = (
        ", ".join(f"{c} x{n}" for c, n in sorted(need_count.items()))
        + (f"; these wait for the game to spawn the plant: {', '.join(waiting)}" if waiting else "")
    )
    log(
        "town needs at the start (game: 1 commercial + 1 industrial each, tier 0"
        + (", balanced across the towns" if balanced else ", tier 1 allowed for cities" if mode == "all" else "")
        + f"): {town_needs_str}"
    )

    log_towns(T, towns)
    log_names(industries)
    log_mst(towns, edges, res)
    log_masses(T, towns, res, edges)
    if T.islets:
        on = [
            any(isl["mask"][it["ij"]] for it in industries if not INDUSTRIES[it["tag"]]["water"])
            for isl in T.islets
        ]
        served = [islet_served(T, isl, industries) for isl in T.islets]
        log(
            f"islands >= {ISLET_SITE_KM2} km^2 without a town: {sum(on)}/{len(on)} with an industry on it, "
            f"{sum(served)}/{len(served)} with one on it or water industries within 1.5 km"
            + "".join(
                f"\n  nothing on it: {isl['km2']:.2f} km^2 at {T.xy(*isl['centre'])}"
                for isl, o in zip(T.islets, on) if not o
            )
        )
    links = chain_links(T, R, towns, industries)
    log_links(links)
    cross = log_interaction(T, R, towns, industries, links) if interact else ()

    if args.grade:
        grade_sites(T, towns, industries, out)

    lua = f"{out}_towns_industries.lua"
    with open(lua, "w", encoding="utf-8", newline="") as f:
        f.write(lua_text(industries, towns))
    png = f"{out}_placement.png"
    n_sea = sum(bool(r.get("sea")) for r in res)
    title = (
        f"{Path(args.map).name}  seed {args.seed}, {mode} industries: {len(towns)} towns, {len(industries)} "
        f"industries; street MST "
        f"{sum(r['ok'] for r in res)}/{len(res) - n_sea} {'road ' if n_sea else ''}edges pass"
        + (f" + {n_sea} sea link{'s' if n_sea > 1 else ''}" if n_sea else "")
        + f"; {cov['share'] * 100:.0f}% of land within {COVER_R / 1000:.1f} km of a town or industry"
    )
    if interact:
        n_linked = len({r["id"] for _, a, b in cross for r in (a, b) if r["worth"]})
        title += f"; {n_linked}/{sum(r['worth'] for r in T.reg)} regions in cross-region chains"
    render(T, towns, industries, png, title, edges, res, links, cov, sites if args.debug else (), cross=cross)

    rows, errors, warns = validate(
        T, towns, industries, res, P.approach, spawn_ok=mode not in ("all", "demand"),
        edges=edges, economy=economy,
    )
    summary(rows, towns, industries)
    n_want = sum(v for v in counts.values())
    log(
        f"\nplaced {len(towns)}/{n_towns} towns, {len(industries)} industries ({n_want} wanted + "
        f"{len(industries) - n_want + sum(n for _, n, _ in P.unplaced)} coverage fill)"
    )
    for tag, n, why in P.unplaced:
        log(f"  not placed: {tag} x{n} - {why}")
    for w in warns:
        log(f"  warning: {w}")
    log(f"written: {lua}, {png}  [{time.monotonic() - t0:.1f} s, {R.calls} route searches]")
    if args.summary_json:
        _write_summary_json(
            args.summary_json,
            towns=towns,
            n_towns=n_towns,
            industries=industries,
            res=res,
            industry_set_str=industry_set_str,
            town_needs_str=town_needs_str,
            economy=economy,
            balanced=balanced,
        )
    if errors:
        log("VALIDATION FAILED:\n  " + "\n  ".join(errors))
        return 1
    log(
        "validation OK: every site passes its 4 m check (water industries on open water with their "
        "clearance, land ones on dry, road-connected land with their slope rules), spacing kept, every "
        "street MST edge buildable" + (" (sea links apart; each landmass's towns connected)" if n_sea else "")
        + ", every input chain and town need supplied"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``tools/place_towns_industries.py``."""
    t0 = time.monotonic()
    ap = build_parser()
    args = ap.parse_args(argv)
    mode = "all" if args.all_industries else args.industries
    keep = set(INDUSTRIES) if mode in ("all", "demand") else set(RAW if mode == "raw" else STARTER)
    counts = {k: (v["count"] if k in keep else 0) for k, v in INDUSTRIES.items()}
    counts.update(SET_COUNTS.get(mode, {}))
    user_counts = _parse_count_overrides(args.count)
    counts.update(user_counts)

    out = args.out or args.map
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    rng = np.random.default_rng(args.seed)

    log(f"analysing {args.map}_heightmap.png")
    T = Terrain(args.map)
    R = Router(T)
    default_econ = THEMES[T.theme].placement_economy if T.theme in THEMES else "all"
    economy = args.economy or default_econ
    T.off = ECONOMY_LACKS[economy] | ECONOMY_IDLE[economy]
    T.fallback = ECONOMY_FALLBACK[economy]
    T.stand_in = set(T.fallback.values())
    balanced = (args.needs or ("legacy" if T.theme == "ria_coast" else "balanced")) == "balanced"
    _apply_economy_filters(counts, T, economy, log_skipped=True)
    if economy != "all":
        log(
            f"  economy {economy}" + ("" if args.economy else f" (default of the {T.theme} theme)")
            + f": no {', '.join(sorted(T.off))}; stand-ins "
            + ", ".join(f"{b} for {a}" for a, b in T.fallback.items()) + " only where the primary finds no site"
        )
    land_km2 = (~T.wet).sum() * DX * DX / 1e6
    zs = ", ".join(f"{ZONE_NAMES[z]} {(T.zone == z).sum() * DX * DX / 1e6:.0f}" for z in ZONE_NAMES)
    log(
        f"  {T.n} px = {(T.n - 1) * PX_FINE / 1000:.2f} km, {T.nc} cells @ {DX:.0f} m; land {land_km2:.0f} km^2, "
        f"sea {T.sea.mean() * 100:.0f}%, river water {T.river.sum() * DX * DX / 1e6:.2f} km^2, "
        f"flat land {T.flat.mean() * 100:.0f}%, deep harbours {len(T.harbours)}"
    )
    log(f"  provinces (km^2): {zs}  [{time.monotonic() - t0:.1f} s]")
    if T.theme != "ria_coast" or len(T.masses) > 1:
        log(
            f"  theme {T.theme}; town landmasses: "
            + ", ".join(f"{m['kind']} {m['km2']:.1f} km^2" for m in sorted(T.masses.values(), key=lambda m: -m["km2"]))
            + f"; other land {(~T.wet & ~T.main).sum() * DX * DX / 1e6:.1f} km^2"
            + (f", {len(T.islets)} islets >= {ISLET_SITE_KM2} km^2" if T.theme == "islands" else "")
            + (", volcano layer" if T.volcano.any() else "")
            + ("; chain routes ship between landmasses" if R.ship else "")
        )
    interact = T.theme == "islands" or len(T.masses) > 1     # interaction regions and cross-region chains
    if interact:
        make_regions(T, R)

    if args.check:
        run_check(T, R, args, out, interact, rng, t0)
        return 0
    return run_place(T, R, args, out, mode, counts, user_counts, economy, balanced, interact, rng, t0)
