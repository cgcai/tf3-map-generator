"""Geographic town site detection, MST-validated selection, sizing, and naming."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import ndimage

from .config import (
    DX,
    EXTRA,
    HILLS,
    KARST,
    MESA,
    RANGE,
    SITES,
    THEME_SPACING,
    TOWN,
    TYPE_ORDER,
    TYPE_ORDER_ISL,
    VILLAGES_ISL,
)
from .grid import Cell, block, cdist, dist_to, edt, log, nms, pick, smooth_noise, window
from .names import NAME_SETS
from .routing import Router, link_check, mst_checks, mst_split, prim_mst, units
from .terrain import Terrain, site_check, town_mask, village_mask

AddSiteFn = Callable[..., bool]


def town_quality(T: Terrain) -> np.ndarray:
    """Room to grow: flat footprint, open plain or valley, water access."""
    rough = T.disk("rough4", TOWN["r_fp"])
    plain = T.disk("flat4", 2000)
    acc = np.maximum(np.exp(-np.maximum(T.d_sea - 300, 0) / 1500), np.exp(-np.maximum(T.d_river - 150, 0) / 800))
    return (1 - rough) ** 2 * T.disk("land", TOWN["r_fp"]) * (0.3 + plain) * (0.55 + 0.45 * acc) * np.exp(-T.h / 300)


def snap(
    T: Terrain,
    ok: np.ndarray,
    tq: np.ndarray,
    anchor: Cell,
    r_m: float,
    pref: np.ndarray | None = None,
    tries: int = 12,
    check: str = "",
) -> Cell | None:
    """Best town footprint within *r_m* of *anchor* that passes the 4 m check."""
    i, j = anchor
    sl, d2 = window(T.h.shape, i, j, int(r_m / DX) + 1)
    s = tq[sl] * np.exp(-d2 / (0.75 * r_m) ** 2)
    if pref is not None:
        s = s * pref[sl]
    s = np.where(ok[sl] & (d2 <= r_m * r_m), s, -np.inf)
    for _ in range(tries):
        k = int(np.argmax(s))
        if not np.isfinite(s.flat[k]):
            return None
        a, b = divmod(k, s.shape[1])
        c = (a + sl[0].start, b + sl[1].start)
        if not site_check(T, *T.xy(*c), "town", check)[1]:
            return c
        block(s, a, b, 64.0)
    return None


def _detect_mouths_and_delta(
    T: Terrain,
    add: AddSiteFn,
    ok_lo: np.ndarray,
    tq: np.ndarray,
    by_water: np.ndarray,
    rivers: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect river mouths / estuary heads and main-river delta market town."""
    seaf = T.sea.ravel()
    A = T.A.ravel()
    r = T.rec
    m = (r >= 0) & ~seaf
    m[m] = seaf[r[m]]
    outlet = m.reshape(T.h.shape)            # land cells draining straight into the sea
    cand = np.flatnonzero(m & (A >= 8.0))
    mouths = nms([divmod(int(k), T.nc) for k in cand], A[cand], 2000.0, 8) if rivers else []
    a_main = mouths[0][1] if mouths else 1.0
    for rank, (c, a) in enumerate(mouths):
        encl = T.disk("land", 1500)[c]
        kind = "estuary" if encl >= 0.45 else "mouth"
        prio = SITES[kind][2] * (a / a_main) ** 0.35 * (1.25 if rank == 0 else 1.0)
        size = SITES[kind][3] * (1.2 if rank == 0 else 0.75 + 0.25 * (a / a_main) ** 0.5)
        add(kind, c, prio, f"{'main ' if rank == 0 else ''}river, {a:.0f} km^2", pref=by_water, size=size)
    if mouths:
        c0 = mouths[0][0]
        d0 = dist_to([c0], T.h.shape)
        delta = ok_lo & (T.slope < 0.03) & (T.h < 8) & (d0 <= 7000) & (d0 >= 2500) & (T.d_sea >= 700)
        if delta.any():
            s = np.where(delta, T.disk("flat3", 1500) * np.exp(-d0 / 5000) * np.exp(-T.d_chan / 1000) * tq, -np.inf)
            add(
                "delta", np.unravel_index(int(np.argmax(s)), s.shape), SITES["delta"][2], "main river delta plain",
                r_m=400.0,
            )
    return outlet, dist_to([c for c, _ in mouths], T.h.shape)


def _detect_confluences(
    T: Terrain,
    add: AddSiteFn,
    ok_up: np.ndarray,
    near_mouth: np.ndarray,
    rivers: bool,
) -> None:
    """Detect stream confluences (>= 3 km^2 tributary) on valley floors."""
    cf = (T.top2 >= 3.0) & ~T.sea & (T.zone != RANGE) & (T.zone != MESA) & (T.h < TOWN["h_up"]) & (near_mouth > 1500)
    cells = np.argwhere(cf)
    for c, a in nms(cells, T.top2[cf], 1500.0, 10) if rivers else ():
        add(
            "confluence", c, SITES["confluence"][2] * min(1.25, (a / 8.0) ** 0.25), f"tributary {a:.0f} km^2",
            ok=ok_up, pref=np.exp(-T.d_water / 400),
        )


def _detect_valley_mouths(T: Terrain, add: AddSiteFn, ok_up: np.ndarray, near_mouth: np.ndarray) -> None:
    """Detect valley mouths where hill streams enter open plains."""
    open1 = T.disk("flat4", 1000)
    near_hills = ndimage.maximum_filter(T.relief, 2 * int(1000 / DX) + 1) >= 150
    q = (
        T.chan & (T.A >= 3.0) & (open1 >= 0.45) & near_hills & (T.up_relief >= 90)
        & (T.zone != RANGE) & (T.zone != MESA)
    ).ravel()
    md = T.main_donor
    entry = q & ~np.where(md >= 0, q[np.maximum(md, 0)], False)
    cells = np.argwhere(entry.reshape(T.h.shape) & (near_mouth > 1500))
    if len(cells):
        val = T.A[cells[:, 0], cells[:, 1]] ** 0.4 * T.up_relief[cells[:, 0], cells[:, 1]] / 150
        for c, v in nms(cells, val, 1800.0, 10):
            add(
                "valley", c, SITES["valley"][2] * min(1.2, 0.6 + 0.2 * v), f"from {T.up_relief[c]:.0f} m relief hills",
                ok=ok_up,
            )


def _detect_basins(T: Terrain, add: AddSiteFn, ok_up: np.ndarray) -> None:
    """Detect inland flat basins ringed by hills."""
    fl = ndimage.binary_opening(T.land & (T.slope < 0.04) & (T.d_sea >= 2500), iterations=2)
    lab, nl = ndimage.label(fl)
    if nl:
        area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
        inner = ndimage.distance_transform_edt(fl)
        poles = ndimage.maximum_position(inner, lab, np.arange(1, nl + 1))
        encl = T.disk("hilly", 2500)
        for k, c in enumerate(poles, 1):
            if area[k] >= 1.0 and encl[c] >= 0.35 and T.zone[c] != MESA:
                add(
                    "basin", c, SITES["basin"][2] * min(1.3, (area[k] / 3) ** 0.25), f"{area[k]:.1f} km^2 basin",
                    ok=ok_up,
                )


def _detect_passes(T: Terrain, R: Router, add: AddSiteFn, ok_up: np.ndarray, tq: np.ndarray) -> None:
    """Detect road passes between major drainage basins and their gateway towns."""
    nc = T.nc
    T.passes = []
    b = T.basin
    keys, hs, loc = [], [], []
    for sl_a, sl_b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        la, lb = b[sl_a], b[sl_b]
        mm = (la != lb) & (la > 0) & (lb > 0)
        if not mm.any():
            continue
        ha, hb = T.h[sl_a][mm], T.h[sl_b][mm]
        lo_, hi_ = np.minimum(la[mm], lb[mm]), np.maximum(la[mm], lb[mm])
        ii, jj = np.nonzero(mm)
        keys.append(lo_ * 1000 + hi_)
        hs.append(np.maximum(ha, hb))
        loc.append(np.where(ha >= hb, ii * nc + jj, (ii + (sl_b[0].start or 0)) * nc + jj + (sl_b[1].start or 0)))
    if keys:
        keys_arr, hs_arr, loc_arr = np.concatenate(keys), np.concatenate(hs), np.concatenate(loc)
        o = np.lexsort((hs_arr, keys_arr))
        first = np.r_[True, keys_arr[o][1:] != keys_arr[o][:-1]]
        rng_near = edt(T.zone == RANGE)
        for k in o[first]:
            if hs_arr[k] < 120:
                continue
            c = divmod(int(loc_arr[k]), nc)
            sides = (int(keys_arr[k] // 1000), int(keys_arr[k] % 1000))
            _, L, _, _ = R.run(R.init_at([c], 120.0))
            got = []
            for side in sides:
                m2 = ok_up & (b == side) & (L >= 500) & (L <= 7000) & (T.h <= hs_arr[k] - 60)
                if m2.any():
                    s = np.where(m2, tq * np.exp(-L / 2500), -np.inf)
                    got.append(np.unravel_index(int(np.argmax(s)), s.shape))
            if len(got) < 2:          # not a road pass
                continue
            in_range = bool(rng_near[c] <= 1500)
            T.passes.append((c, float(hs_arr[k]), in_range))
            for g in got:
                add(
                    "gateway", g, SITES["gateway"][2] * (1.15 if in_range else 0.8),
                    f"foot of the {hs_arr[k]:.0f} m {'range' if in_range else 'hill'} pass", ok=ok_up,
                )


def _detect_karst_towns(
    T: Terrain,
    add: AddSiteFn,
    ok_lo: np.ndarray,
    tq: np.ndarray,
    rivers: bool,
) -> None:
    """Detect karst river towns on flat floors among karst towers."""
    K = T.zone == KARST
    if K.any() and rivers:
        Kd = ndimage.binary_dilation(K, iterations=int(400 / DX))
        near_r = (T.d_river <= 600) | (T.d_chan <= 300)
        s = np.where(ok_lo & Kd & near_r, tq * (0.2 + 10 * T.karst_density) * np.exp(-T.d_water / 600), -np.inf)
        for _ in range(3):
            k = int(np.argmax(s))
            if not np.isfinite(s.flat[k]):
                break
            c = divmod(k, T.nc)
            if add("karst", c, SITES["karst"][2], f"{T.karst_density[c] * 100:.0f}% towers around"):
                block(s, *c, 3000.0)
            else:
                block(s, *c, 300.0)


def _detect_bays_and_coves(T: Terrain, add: AddSiteFn, near_mouth: np.ndarray, rivers: bool) -> None:
    """Detect bay-head towns, sheltered coves, and island cove fishing villages."""
    shore_sea = T.sea & (T.d_land <= 1.5 * DX)
    g = np.where(shore_sea, T.bay, 0.0)
    heads = shore_sea & (g >= ndimage.maximum_filter(g, 2 * int(1200 / DX) + 1) - 1e-6) & (g >= 800)
    cells = np.argwhere(heads & (near_mouth > 2000))
    if len(cells):
        for c, gd in nms(cells, g[heads & (near_mouth > 2000)], 2000.0, 12):
            kind = "bayhead" if gd >= 2000 else "cove"
            if (
                not add(
                    kind, c, SITES[kind][2] * min(1.3, (gd / 2500) ** 0.3), f"{gd / 1000:.1f} km into the bay",
                    pref=np.exp(-T.d_sea / 600),
                )
                and not rivers
            ):
                for check in ("village", "village_r"):   # islands: a fishing village where only a village fits
                    if add(
                        "fishing", c, SITES["fishing"][2], f"cove fishing village {gd / 1000:.1f} km into the bay",
                        ok=village_mask(T, check == "village_r") & (T.d_water >= TOWN["shore"]),
                        pref=np.exp(-T.d_sea / 400), r_m=700.0, check=check, shore_road=True,
                    ):
                        break


def _detect_archipelago_towns(T: Terrain, add: AddSiteFn, ok_lo: np.ndarray, ok_up: np.ndarray) -> None:
    """Detect karst-bay towns on the mainland shore facing each island archipelago."""
    for arch in T.archipelagos:
        d_a = edt(arch["mask"])
        coast = T.main & ~T.islands & (T.d_sea <= 400) & (d_a <= 5000)
        if not coast.any():
            continue
        pref = np.exp(-d_a / 2000) * np.exp(-T.d_sea / 700)
        cells = np.argwhere(coast)                       # a few anchors along the facing shore
        for c, v in nms(cells, -d_a[coast], 2000.0, 3):
            for ok_, r_ in (
                (ok_lo & ~T.islands, 1500.0),
                (ok_up & ~T.islands, 2500.0),
                (town_mask(T, 400, 600, 84) & ~T.islands, 3000.0),
            ):
                if add(
                    "islands", c, SITES["islands"][2] * float(np.exp(v / 4000)), f"faces {arch['n']} karst islands",
                    ok=ok_, pref=pref, r_m=r_,
                ):
                    break


def _detect_generic_sites(
    T: Terrain,
    sites: list[dict[str, Any]],
    tq: np.ndarray,
    rng: np.random.Generator,
    rivers: bool,
) -> None:
    """Detect generic coastal-plain, plain, and hill-valley towns (river themes only)."""
    if not rivers:
        return
    noise = np.clip(1 + 0.15 * smooth_noise(T.h.shape, rng, 600), 0.6, 1.4)
    taken = np.zeros(T.h.shape, bool)
    for f, (h_max, edge, shore, loose) in (
        (1.0, (TOWN["h_max"], None, None, False)),
        (0.75, (250, 800, None, False)),
        (0.55, (400, 600, 84, False)),
        (0.4, (400, 600, 84, True)),
    ):
        ok = town_mask(T, h_max, edge, shore, loose) & ~taken
        s = np.where(ok, tq * noise, -np.inf)
        st = "loose" if loose else ""
        picks, _ = pick(s, 80, 1100.0, lambda i, j: not site_check(T, *T.xy(i, j), "town", st)[1], tries=200)
        for c in picks:
            kind = (
                "upland" if loose
                else "coast" if T.d_sea[c] < 2000
                else "upland" if T.zone[c] == HILLS or T.h[c] > 100
                else "plain"
            )
            sites.append(dict(
                kind=kind, ij=c, anchor=c, prio=f * SITES[kind][2] * (0.5 + 0.5 * float(tq[c])),
                note=f"{T.d_sea[c] / 1000:.1f} km from the sea, h {T.h[c]:.0f} m"
                + (", small (rougher footprint)" if loose else ""),
                size=SITES[kind][3] * (0.8 if loose else 1.0), q=float(tq[c]), check=st,
            ))
            sl, d2 = window(T.h.shape, *c, int(1100 / DX) + 1)
            taken[sl] |= d2 <= 1100 ** 2


def find_sites(T: Terrain, R: Router, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Candidate town sites by geography. Returns dicts ``{kind, ij, anchor, prio, size, note, ...}``."""
    ok_lo, ok_up = town_mask(T, TOWN["h_max"]), town_mask(T, TOWN["h_up"])
    tq = town_quality(T)
    tq = tq / max(1e-9, float(tq[ok_lo].max()) if ok_lo.any() else 1.0)
    sites: list[dict[str, Any]] = []

    def add(
        kind: str,
        anchor: Cell,
        prio: float,
        note: str,
        ok: np.ndarray = ok_lo,
        pref: np.ndarray | None = None,
        r_m: float | None = None,
        size: float | None = None,
        check: str = "",
        shore_road: bool = False,
    ) -> bool:
        c = snap(T, ok, tq, anchor, r_m or SITES[kind][4], pref, check=check)
        if c is None:
            return False
        if shore_road:                       # an island village needs a road (grade <= 10 %) to its shore
            L = R.run(R.init_at([c], 48.0), mode="road")[1]
            if not (L[R.shore] <= 3000).any():
                return False
        sites.append(dict(
            kind=kind, ij=c, anchor=anchor, prio=float(prio), note=note,
            size=size or SITES[kind][3], q=float(tq[c]),
        ))
        if check:
            sites[-1]["check"] = check
        return True

    by_water = np.exp(-T.d_water / 500)
    rivers = T.theme != "islands"            # islands theme: no rivers, no river site types
    outlet, near_mouth = _detect_mouths_and_delta(T, add, ok_lo, tq, by_water, rivers)
    _detect_confluences(T, add, ok_up, near_mouth, rivers)
    _detect_valley_mouths(T, add, ok_up, near_mouth)
    _detect_basins(T, add, ok_up)
    _detect_passes(T, R, add, ok_up, tq)
    _detect_karst_towns(T, add, ok_lo, tq, rivers)
    _detect_bays_and_coves(T, add, near_mouth, rivers)
    _detect_archipelago_towns(T, add, ok_lo, ok_up)
    if not rivers:
        island_sites(T, add, ok_lo, ok_up, outlet)
        plain_sites(T, add)
    _detect_generic_sites(T, sites, tq, rng, rivers)
    if len(T.masses) > 1:
        mass_villages(T, sites, add)
    for k, s_ in enumerate(sites):
        s_["id"] = k
    return sites


def plain_sites(T: Terrain, add: AddSiteFn) -> None:
    """Islands theme, towns on the plains (no filler) plus tableland top."""
    fl = ndimage.binary_opening(T.land & T.main & (T.slope < 0.04), iterations=2)
    lab, nl = ndimage.label(fl)
    area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
    area[0] = 0
    for k in np.argsort(-area, kind="stable"):
        if area[k] < 0.8:
            break
        m = lab == k
        inner = np.where(m, ndimage.distance_transform_edt(m), 0.0)
        poles: list[Cell] = []
        for _ in range(1 + int((area[k] - 0.8) // 5)):
            d = dist_to(poles, T.h.shape) if poles else np.full(T.h.shape, 1e9)
            sc = np.where(m & (d >= 2500), inner, -1.0)
            c = np.unravel_index(int(np.argmax(sc)), sc.shape)
            if sc[c] <= 0:
                break
            poles.append((int(c[0]), int(c[1])))
        for c in poles:
            kind = "coast" if T.d_sea[c] < 2000 else "plain"
            add(
                kind, c, SITES[kind][2] * min(2.0, (area[k] / 2.0) ** 0.4),
                f"centre of a {area[k]:.1f} km^2 {'coastal ' if kind == 'coast' else ''}plain", r_m=1200.0,
            )
    xy = T.settings.get("plateau_island_xy_m")
    if xy:                                   # the tableland's top: a town up there (its own landmass)
        add(
            "plateau", T.cell(*xy), SITES["plateau"][2], "on the tableland top",
            ok=town_mask(T, 600, 600, 84, mesa_ok=True), r_m=1500.0,
        )


def necks(T: Terrain, r_m: float = 600.0, part_km2: float = 1.0) -> list[tuple[Cell, float]]:
    """Isthmuses and tombolos joining two broad parts of >= *part_km2*."""
    land = ~T.wet
    broad = land & (edt(T.d_water > r_m) <= r_m + DX)
    lb, nb = ndimage.label(broad)
    area = np.bincount(lb.ravel(), minlength=nb + 1) * DX * DX / 1e6
    area[0] = 0
    lt, nt = ndimage.label(land & ~broad, structure=np.ones((3, 3)))
    out: list[tuple[Cell, float]] = []
    for k, sl in enumerate(ndimage.find_objects(lt), 1):
        sl = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in sl)
        mk = lt[sl] == k
        if mk.sum() < 6:
            continue
        ring = ndimage.binary_dilation(mk, iterations=2) & ~mk
        parts = np.unique(lb[sl][ring])
        if (area[parts[parts > 0]] >= part_km2).sum() < 2:
            continue
        ii, jj = np.nonzero(mk)                      # the neck cell nearest its centroid
        q = int(np.argmin((ii - ii.mean()) ** 2 + (jj - jj.mean()) ** 2))
        c = (int(ii[q]) + sl[0].start, int(jj[q]) + sl[1].start)
        out.append((c, 2 * float(T.d_water[c])))
    return out


def island_sites(
    T: Terrain,
    add: AddSiteFn,
    ok_lo: np.ndarray,
    ok_up: np.ndarray,
    outlet: np.ndarray,
) -> None:
    """Islands-theme town sites: harbour, bay-head beach, isthmus, and volcano-flank villages."""
    for hb in T.harbours:                    # a town by the natural harbour (players build the port)
        add(
            "harbour", hb, SITES["harbour"][2], "by the natural deep-water harbour",
            pref=np.exp(-T.d_harbour / 800) * np.exp(-T.d_sea / 500),
        )
    bay = ndimage.maximum_filter(T.bay, 2 * int(300 / DX) + 1)
    encl, flat = T.disk("land", 1500), T.disk("flat4", 600)
    q = outlet & (T.A >= 1.0) & T.main & ((bay >= 500) | (encl >= 0.5)) & (flat >= 0.15)
    cells = np.argwhere(q)
    if len(cells):
        val = T.A[q] ** 0.3 * (0.5 + encl[q]) * (0.3 + flat[q])
        for c, v in nms(cells, val, 2000.0, 10):
            add(
                "beach", c, SITES["beach"][2] * min(1.25, (T.A[c] / 3) ** 0.2),
                f"{T.A[c]:.1f} km^2 valley reaching a bay {bay[c] / 1000:.1f} km deep",
                pref=np.exp(-T.d_sea / 700), size=SITES["beach"][3] * min(1.2, (T.A[c] / 3) ** 0.15),
            )
    for c, w in necks(T, 350.0, 0.25):       # tombolos and isthmuses (an islet tied on counts as a part)
        if T.main[c]:                        # a town on the neck (or by it), else a village on it
            note = f"on a {w:.0f} m wide isthmus joining two parts of the island"
            if not add(
                "tombolo", c, SITES["tombolo"][2], note, ok=ok_up,
                pref=np.exp(-dist_to([c], T.h.shape) / 500), r_m=800.0,
            ):
                for check in ("village", "village_r"):
                    if add(
                        "tombolo", c, SITES["tombolo"][2] * 0.5, note, ok=village_mask(T, check == "village_r"),
                        r_m=500.0, size=0.7, check=check,
                    ):
                        break
    if T.volcano.any():                      # villages on the volcano's lower slopes
        d_v = edt(T.volcano)
        for check in ("village", "village_r"):
            ok = (
                village_mask(T, check == "village_r") & (d_v <= 800) & (T.h >= 25) & (T.h <= 450)
                & (T.d_water >= 150) & (T.zone != MESA)
            )
            cells = np.argwhere(ok)
            if not len(cells):
                continue
            val = (1 - T.disk("rough4", TOWN["village"]["r_fp"])[ok]) * np.exp(-np.abs(T.h[ok] - 150) / 200)
            got = sum(
                add(
                    "volcano", c, SITES["volcano"][2], f"lower slopes of the volcano, h {T.h[c]:.0f} m", ok=ok,
                    check=check, shore_road=True,
                )
                for c, _ in nms(cells, val, 2500.0, 3)
            )
            if got:
                break


def mass_villages(T: Terrain, sites: Sequence[dict[str, Any]], add: AddSiteFn) -> None:
    """Villages on town landmasses other than the main one that have no town site."""
    have = {int(T.mass_lab[s["ij"]]) for s in sites}
    rough = 1 - T.disk("rough4", TOWN["village"]["r_fp"])
    for k, ms in T.masses.items():
        if ms["kind"] == "main" or k in have:
            continue
        on = T.mass_lab == k
        for check in ("village", "village_r"):
            ok = village_mask(T, check == "village_r") & on & (T.d_water >= TOWN["shore"])
            cells = np.argwhere(ok)
            if not len(cells):
                continue
            val = (np.exp(-T.d_sea / 800) * rough)[ok]
            got = 0
            for c, _ in nms(cells, val, 2500.0, 1 if ms["kind"] == "islet" else 3):
                kind = "islet" if ms["kind"] == "islet" else "fishing" if T.d_sea[c] <= 800 else "village"
                got += add(
                    kind, c, SITES[kind][2] * min(1.2, ms["km2"] ** 0.2) if kind == "islet" else SITES[kind][2],
                    f"{ms['km2']:.1f} km^2 {'islet' if kind == 'islet' else 'island, too rough for a town'}",
                    ok=ok, check=check, shore_road=True,
                )
            if got:
                break


def extra_sites(T: Terrain, avoid: Sequence[Cell] = (), gap: float = 0.0) -> list[dict[str, Any]]:
    """Candidate extra villages (coastal fishing, valley-mouth, plain, upland) for ``--target``."""
    V = TOWN["village"]
    r = V["r_fp"]
    room = (1 - T.disk("rough4", r)) ** 2 * (0.4 + 0.6 * np.clip(T.disk("flat4", 600) / 0.6, 0, 1))
    hilly = ndimage.maximum_filter(T.relief, 2 * int(1000 / DX) + 1) >= 100
    shelter = np.clip(T.disk("land", 1500) / 0.6, 0, 1)
    seaf, rec = T.sea.ravel(), T.rec
    out_m = (rec >= 0) & ~seaf
    out_m[out_m] = seaf[rec[out_m]]
    out_m = out_m.reshape(T.h.shape) & (T.A >= 0.4)
    q = ((T.A >= 0.5) & ~T.sea & (T.disk("flat4", 600) >= 0.35)).ravel()
    md = T.main_donor
    entry = (q & ~np.where(md >= 0, q[np.maximum(md, 0)], False)).reshape(T.h.shape)
    am = (out_m | entry) & hilly & (T.up_relief >= 40) & T.main
    if am.any():
        dv, ind = ndimage.distance_transform_edt(~am, return_indices=True)
        a_at = T.A[ind[0], ind[1]]
        vm = np.clip((a_at / 1.5) ** 0.3, 0, 1) * np.exp(-(dv * DX / 350.0) ** 2)
    else:
        a_at, vm = np.zeros(T.h.shape), np.zeros(T.h.shape)
    fl = ndimage.binary_opening(T.land & T.main & (T.slope < 0.04), iterations=2)
    lab, nl = ndimage.label(fl)
    area = np.bincount(lab.ravel(), minlength=nl + 1) * DX * DX / 1e6
    area[0] = 0
    inner = ndimage.distance_transform_edt(fl) * DX
    pa = area[lab]
    pv = np.where((pa >= 0.4) & fl, np.clip((pa / 1.5) ** 0.3, 0, 1) * np.clip(inner / 150.0, 0, 1), 0.0)
    up = np.where(
        ((T.zone == HILLS) | (T.zone == RANGE)) & (T.h > 15) & (T.h < V["h_max"]),
        (0.4 + np.exp(-T.d_chan / 300.0)) / 1.4 * (0.6 + 0.4 * np.clip(T.h / 300.0, 0, 1)),
        0.0,
    )
    types = {
        "fishing": np.where(
            (T.d_sea <= 600) & (T.h <= 40),
            (0.5 + 0.5 * shelter) * np.exp(-np.maximum(T.d_sea - 150, 0) / 450.0),
            0.0,
        ),
        "vvillage": vm,
        "pvillage": pv,
        "village": up,
    }
    out: list[dict[str, Any]] = []
    d_avoid = dist_to(list(avoid), T.h.shape) if len(avoid) else None
    for kind, val in types.items():
        for check in ("village", "village_r"):
            ok = (
                village_mask(T, check == "village_r") & T.main & (T.d_water >= TOWN["shore"]) & (T.zone != MESA)
                & (val > 0)
            )
            sc = np.where(ok, room * val * (0.75 if check == "village_r" else 1.0), -np.inf)
            sc[sc < EXTRA["q_min"]] = -np.inf
            if d_avoid is not None:
                sc[d_avoid < gap] = -np.inf
            picks, _ = pick(
                sc, 60, EXTRA["grid"], lambda i, j: not site_check(T, *T.xy(i, j), "town", check)[1], tries=150,
            )
            for c in picks:
                if any(o["kind"] == kind and cdist(o["ij"], c) < EXTRA["grid"] for o in out):
                    continue
                qv = float(sc[c])
                if kind == "fishing":
                    note = (
                        f"coastal fishing village, {T.d_sea[c]:.0f} m from the shore, "
                        f"{T.disk('land', 1500)[c] * 100:.0f}% land within 1.5 km"
                    )
                elif kind == "vvillage":
                    note = (
                        f"where a {a_at[c]:.1f} km^2 valley opens onto the "
                        f"{'coast' if T.d_sea[c] <= 800 else 'plain'}"
                    )
                elif kind == "pvillage":
                    note = f"on a {pa[c]:.1f} km^2 plain patch"
                else:
                    note = (
                        f"{'upper valley' if T.d_chan[c] <= 300 else 'hill shelf'}, h {T.h[c]:.0f} m, "
                        f"{T.d_sea[c] / 1000:.1f} km from the sea"
                    )
                out.append(dict(
                    kind=kind, ij=c, anchor=c, prio=SITES[kind][2] * qv, q=qv, size=SITES[kind][3],
                    check=check, gapfill=True, extra=True,
                    note=note + f", quality {qv:.2f}" + (", rougher footprint" if check == "village_r" else ""),
                ))
    return out


class TownPicker:
    """Greedy MST-validated town site selector with gap-fill and extra-village passes."""

    def __init__(self, T: Terrain, R: Router, sites: list[dict[str, Any]], avoid: Sequence[Cell] = ()) -> None:
        self.T: Terrain = T
        self.R: Router = R
        self.sites: list[dict[str, Any]] = sites
        self.avoid: list[Cell] = list(avoid)
        self.cache: dict[tuple[int, int], dict[str, Any]] = {}
        self.chosen: list[dict[str, Any]] = []
        self.skipped: set[int] = set()

    def free(self, s: dict[str, Any], sel: Sequence[dict[str, Any]], sp: float) -> bool:
        """Return True if *s* respects spacing *sp* from *sel* and 1300 m from *avoid*."""
        return (
            all(cdist(s["ij"], t["ij"]) >= sp for t in sel)
            and all(cdist(s["ij"], a) >= 1300.0 for a in self.avoid)
        )

    def eff(self, s: dict[str, Any], sel: Sequence[dict[str, Any]]) -> float:
        """Effective priority combining base priority, kind diversity, spread, and landmass balance."""
        same = sum(t["kind"] == s["kind"] for t in sel)
        dn = min((cdist(s["ij"], t["ij"]) for t in sel), default=9e9)
        e = s["prio"] * 0.78 ** same * (0.55 + 0.45 * min(1.0, dn / 5000.0))
        M = self.T.masses
        if len(M) > 1:                       # share the towns out by land: damp a landmass past 1.5 x its share
            k = int(self.T.mass_lab[s["ij"]])
            have = sum(int(self.T.mass_lab[t["ij"]]) == k for t in sel)
            if k in M and have + 1 > 1.5 * M[k]["km2"] / sum(m["km2"] for m in M.values()) * (len(sel) + 1) + 1:
                e *= 0.5
        return e

    def check(self, a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        """Cached ``link_check`` between two candidate site dicts."""
        key = (min(a["id"], b["id"]), max(a["id"], b["id"]))
        if key not in self.cache:
            self.cache[key] = link_check(self.T, self.R, a["ij"], b["ij"])
        return self.cache[key]

    def evaluate(
        self,
        sel: Sequence[dict[str, Any]],
    ) -> tuple[tuple[int, int], list[tuple[int, int]], list[dict[str, Any]]]:
        """Return ``((failing_edges_and_splits, warnings), edges, checks)``."""
        edges = prim_mst([s["ij"] for s in sel])
        res = [self.check(sel[a], sel[b]) for a, b in edges]
        bad = (
            sum(not r["ok"] and not r.get("sea") for r in res)
            + mst_split(self.T, [s["ij"] for s in sel], res, edges)
        )
        warn = sum(r["warn"] for r in res)
        sealed = sum(v["level"] <= 1 for v in (self.T.ridges or {}).values())
        if self.T.ridges is not None:        # (interaction regions) one ridge link per sealed ridge by design;
            bad += max(0, sum(bool(r.get("by_design")) for r in res) - sealed)   # every other edge the editor
            bad += sum(bool(r.get("ridge")) and not r.get("by_design") for r in res)   # tries must be buildable
        return (bad, warn), edges, res

    def fits(self, s: dict[str, Any]) -> bool:
        """Return True if adding *s* keeps the street MST valid and has shore access."""
        return self.evaluate(self.chosen + [s])[0][0] == 0 and self.landing(s)

    def landing(self, s: dict[str, Any]) -> bool:
        """A town off the main unit needs a road (grade <= 10 %) to its shore within 3 km."""
        T = self.T
        if not self.R.ship or int(units(T)[s["ij"]]) == T.main_unit or (
            T.main_unit < 0 and T.masses.get(int(T.mass_lab[s["ij"]]), {}).get("kind") == "main"
        ):
            return True
        if "landing" not in s:
            L = self.R.run(self.R.init_at([s["ij"]], 48.0), mode="road")[1]
            s["landing"] = bool((L[self.R.shore] <= 3000).any())
        return s["landing"]

    def next_town(self, sp: float, k: int = 3) -> dict[str, Any] | None:
        """Of the first *k* free sites that keep every MST edge passing, pick fewest warnings."""
        sel = self.chosen
        cs = sorted((s for s in self.sites if s not in sel and self.free(s, sel, sp)), key=lambda s: -self.eff(s, sel))
        ok = []
        for s in cs:
            sc, _, _ = self.evaluate(sel + [s])
            if sc[0] == 0 and self.landing(s):
                ok.append((sc[1], len(ok), s))
                if len(ok) >= k:
                    break
            else:
                self.skipped.add(s["id"])
        return min(ok, key=lambda o: (o[0], o[1]))[2] if ok else None

    def choose(self, n: int) -> list[dict[str, Any]]:
        """Select up to *n* towns best-first across site types, regions, and priority."""
        for sp in THEME_SPACING.get(self.T.theme, {}).get("town", (TOWN["spacing"], TOWN["min_spacing"])):
            if len(self.chosen) >= n:
                break
            if self.chosen:
                log(f"  towns: spacing relaxed to {sp:.0f} m")
            else:
                T = self.T
                for kind in (TYPE_ORDER_ISL if T.theme == "islands" else TYPE_ORDER) + ["islands"] * 3:
                    cs = sorted(
                        (s for s in self.sites if s["kind"] == kind and s not in self.chosen
                         and self.free(s, self.chosen, sp)),
                        key=lambda s: -s["prio"],
                    )[:3]
                    for s in cs:
                        if len(self.chosen) < n and self.fits(s):
                            self.chosen.append(s)
                            break
                # every town landmass (islets apart: they compete by priority) gets a town, and with
                # interaction regions every region on one (both sides of a dividing ridge)
                if T.reg:
                    assert T.region is not None
                    lab = T.region
                    target_units = [
                        r["id"] for r in sorted(T.reg, key=lambda r: -r["km2"]) if r["worth"]
                        and r["mass"] in T.masses and T.masses[r["mass"]]["kind"] != "islet"
                    ]
                else:
                    lab = T.mass_lab
                    target_units = sorted(
                        (k for k in T.masses if T.masses[k]["kind"] != "islet" and len(T.masses) > 1),
                        key=lambda k: -T.masses[k]["km2"],
                    )
                for k in target_units:
                    if any(lab[s["ij"]] == k for s in self.chosen):
                        continue
                    cs = sorted(
                        (s for s in self.sites if lab[s["ij"]] == k and s not in self.chosen
                         and self.free(s, self.chosen, sp)),
                        key=lambda s: -self.eff(s, self.chosen),
                    )[:6]
                    for s in cs:
                        if len(self.chosen) < n and self.fits(s):
                            self.chosen.append(s)
                            break
            while len(self.chosen) < n:
                s = self.next_town(sp)
                if s is None:
                    break
                self.chosen.append(s)
        return list(self.chosen)

    def gap_fill(self, n: int, keep_off: Sequence[Cell] = (), gap: float = 1000.0) -> list[dict[str, Any]]:
        """Small towns on footprints still free: >= min_spacing from towns, MST still passing."""
        T, new = self.T, []
        tq = town_quality(T)
        pts = list(keep_off) + self.avoid
        off = dist_to(pts, T.h.shape) if pts else None
        if T.theme == "islands":                # only upland villages on shelves and spurs, no filler
            return self.villages(min(n, len(self.chosen) + VILLAGES_ISL), off, gap)
        new += self.villages(n, off, gap)
        for st, ok in (("", town_mask(T, 400, 600, 84)), ("loose", town_mask(T, 400, 600, 84, True))):
            while len(self.chosen) < n:
                m = ok & (dist_to([s["ij"] for s in self.chosen], T.h.shape) >= TOWN["min_spacing"])
                if off is not None:
                    m &= off >= max(gap, 1300.0 if not keep_off else gap)
                picks, _ = pick(
                    np.where(m, tq, -np.inf), 12, TOWN["min_spacing"],
                    lambda i, j: not site_check(T, *T.xy(i, j), "town", st)[1], tries=150,
                )
                added = False
                for c in picks:
                    kind = "coast" if T.d_sea[c] < 2000 else "upland" if T.zone[c] == HILLS or T.h[c] > 100 else "plain"
                    s = dict(
                        kind=kind if not st else "upland", ij=c, anchor=c, prio=0.5, size=0.75,
                        q=float(tq[c]), check=st, id=len(self.sites), gapfill=True,
                        note=f"gap fill, {T.d_sea[c] / 1000:.1f} km from the sea, h {T.h[c]:.0f} m"
                        + (", rougher footprint" if st else ""),
                    )
                    self.sites.append(s)
                    if self.fits(s):
                        self.chosen.append(s)
                        new.append(s)
                        added = True
                        break
                    self.skipped.add(s["id"])
                if not added:
                    break
        return new

    def villages(self, n: int, off: np.ndarray | None = None, gap: float = 1000.0) -> list[dict[str, Any]]:
        """Small villages up rivers and on mountain shelves (cap *n*, not a target)."""
        T, V, new = self.T, TOWN["village"], []
        r = V["r_fp"]
        rough, dry, ms = T.disk("rough4", r), T.disk("land", r), T.dry_slope(r)
        for check, (r_max, d_min, s_max) in (
            ("village", (V["rough"], V["dry"], V["slope"])),
            ("village_r", V["relaxed"]),
        ):
            ok = (
                T.land & T.main & ((T.zone == HILLS) | (T.zone == RANGE)) & (T.h < V["h_max"]) & (T.h > 15)
                & (rough <= r_max) & (dry >= d_min) & (ms < s_max) & (T.d_water >= 150)
                & (T.d_head >= TOWN["head"]) & (T.d_edge >= 600) & (T.zone != MESA)
            )
            if off is not None:
                ok &= off >= gap
            valley = np.exp(-T.d_chan / 300.0)                       # by a stream (upper course) ...
            shelf = (1.0 - rough) ** 2                               # ... or a flat shelf
            while len(self.chosen) < n:
                d_t = dist_to([s["ij"] for s in self.chosen], T.h.shape)
                m = ok & (d_t >= (2500.0 if T.theme == "islands" else V["spacing"]))
                score = np.where(
                    m,
                    (0.4 + valley) * shelf * np.clip(d_t / 4000.0, 0.3, 1.0)
                    * (0.6 + 0.4 * np.clip(T.h / 300.0, 0.0, 1.0)),
                    -np.inf,
                )
                picks, _ = pick(
                    score, 10, V["spacing"],
                    lambda i, j: not site_check(T, *T.xy(i, j), "town", check)[1], tries=150,
                )
                added = False
                for c in picks:
                    where = (
                        ("upper valley" if T.theme == "islands" else "upper course") if T.d_chan[c] <= 300
                        else "mountain shelf"
                    )
                    s = dict(
                        kind="village", ij=c, anchor=c, prio=0.4, size=V["size"], q=float(shelf[c]),
                        check=check, id=len(self.sites), gapfill=True,
                        note=f"{where}, h {T.h[c]:.0f} m, {T.d_sea[c] / 1000:.1f} km from the sea"
                        + (", rougher footprint" if check == "village_r" else ""),
                    )
                    self.sites.append(s)
                    if self.fits(s):
                        self.chosen.append(s)
                        new.append(s)
                        added = True
                        break
                    self.skipped.add(s["id"])
                if not added:
                    break
        return new

    def extras(
        self,
        cands: Sequence[dict[str, Any]],
        target: int,
        cap: int,
        high: int | None = None,
    ) -> list[dict[str, Any]]:
        """Add the best extra village sites up to *target* (never past *cap*), allowing pairs."""
        new: list[dict[str, Any]] = []
        T = self.T
        high = min(cap, high or target)
        for s in cands:
            s["id"] = len(self.sites)
            self.sites.append(s)

        good, marginal = THEME_SPACING.get(T.theme, {}).get("extra", (EXTRA["spacing"], EXTRA["marginal"]))

        def gap(s: dict[str, Any]) -> float:
            return marginal if s["q"] < EXTRA["q_good"] or s["check"] != "village" else good

        def eff(s: dict[str, Any]) -> float:
            dn = min((cdist(s["ij"], t["ij"]) for t in self.chosen), default=9e9)
            same = sum(t["kind"] == s["kind"] for t in new)
            a, b = EXTRA["spread"]
            return s["prio"] * 0.7 ** same * (0.1 + 0.9 * float(np.clip((dn - a) / (b - a), 0.0, 1.0)))

        while len(self.chosen) < min(target, cap):
            order = sorted(
                (s for s in cands if s not in self.chosen and self.free(s, self.chosen, gap(s))
                 and eff(s) >= EXTRA["eff_min"]),
                key=lambda s: -eff(s),
            )
            got = next((s for s in order if self.fits(s)), None)
            if got is not None:
                self.chosen.append(got)
                new.append(got)
                continue
            if len(self.chosen) + 2 > high:
                break
            top, pair = order[:16], None
            pairs = sorted(
                ((a, b) for k, a in enumerate(top) for b in top[k + 1:]
                 if cdist(a["ij"], b["ij"]) >= max(gap(a), gap(b))),
                key=lambda p: -eff(p[0]) - eff(p[1]),
            )
            for a, b in pairs:
                if self.evaluate(self.chosen + [a, b])[0][0] == 0 and self.landing(a) and self.landing(b):
                    pair = (a, b)
                    break
            if pair is None:
                for s in order:              # why the sites still free and worth it were not taken
                    self.skipped.add(s["id"])
                    sel = self.chosen + [s]
                    _, edges, res = self.evaluate(sel)
                    why = [
                        f"{T.xy(*sel[e[0]]['ij'])}-{T.xy(*sel[e[1]]['ij'])} {'; '.join(r['why'])}"
                        for e, r in zip(edges, res) if (not r["ok"] and not r.get("sea"))
                        or (r.get("ridge") and not r.get("by_design"))
                    ]
                    log(
                        f"  extra {SITES[s['kind']][0]} at {T.xy(*s['ij'])} not taken: street MST edge "
                        + (" / ".join(why) if why else "split (a landmass's towns not connected)")
                    )
                break
            self.chosen += list(pair)
            new += list(pair)
        return new

    def report(self, n: int) -> None:
        """Log skipped candidates and shortfall against cap *n*."""
        sk = self.skipped - {s["id"] for s in self.chosen}
        if sk:
            log(f"  towns: {len(sk)} candidate sites skipped - their street connection would fail")
        if len(self.chosen) < n:
            log(
                f"  towns: only {len(self.chosen)}/{n} sites - not enough flat, dry, connected land "
                f"{TOWN['min_spacing'] / 1000:.1f} km apart (footprint {TOWN['r_fp']:.0f} m)"
            )

    def result(self) -> tuple[list[tuple[int, int]], list[dict[str, Any]]]:
        """Return the street MST edges and check results for the chosen towns."""
        return mst_checks(self.T, self.R, [s["ij"] for s in self.chosen])


def label_island_towns(T: Terrain, chosen: Sequence[dict[str, Any]]) -> None:
    """Promote nearest facing generic town to karst-bay role for archipelagos lacking one."""
    for arch in T.archipelagos:
        if any(s["kind"] == "islands" and arch["n"] and f"faces {arch['n']} " in s["note"] for s in chosen):
            continue
        d = edt(arch["mask"])
        cs = [
            s for s in chosen if s["kind"] in ("coast", "plain", "upland") and d[s["ij"]] <= 4000
            and T.d_sea[s["ij"]] <= 1500
        ]
        if cs:
            s = min(cs, key=lambda s: d[s["ij"]])
            s["kind"] = "islands"
            s["note"] = f"faces {arch['n']} karst islands ({d[s['ij']] / 1000:.1f} km)"
            s["size"] = max(s["size"], SITES["islands"][3] * 0.9)


def make_towns(
    T: Terrain,
    chosen: Sequence[dict[str, Any]],
    rng: np.random.Generator,
    names: tuple[list[str], list[str]] | None = None,
) -> tuple[list[dict[str, Any]], tuple[list[str], list[str]]]:
    """Assign sizes by site type/room to grow and regional names (largest get MAJOR names)."""
    cap = T.disk("flat4", 1500)
    raw = np.array([cap[s["ij"]] for s in chosen])
    rank = np.empty(len(chosen))
    rank[np.argsort(-raw)] = np.arange(len(chosen)) / max(1, len(chosen) - 1)
    towns: list[dict[str, Any]] = []
    for s, q in zip(chosen, rank):
        mean = s["size"] * (1.12 - 0.24 * q)
        sf = np.clip(mean * np.exp(rng.normal(0, 0.1, 3)), 0.6, 3.2)
        x, y = T.xy(*s["ij"])
        towns.append(dict(
            ij=s["ij"], x=x, y=y, size=[round(float(v), 2) for v in sf], kind=s["kind"],
            note=s["note"], coastal=bool(T.d_sea[s["ij"]] < 2000), check=s.get("check", ""),
        ))
    major0, names0, spare = NAME_SETS.get(T.theme, NAME_SETS["ria_coast"])
    if names is None:
        pool = list(dict.fromkeys(names0))
        rng.shuffle(pool)
        names = (pool, list(major0))
    pool, major = names
    for k, t in enumerate(sorted(towns, key=lambda t: -sum(t["size"]))):
        if sum(t["size"]) / 3 >= 1.8 and major:
            t["name"] = major.pop(0)
        else:
            t["name"] = pool.pop() if pool else major.pop(0) if major else f"{spare} {k}"
    return towns, names
