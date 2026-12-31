"""Interaction regions: landmasses, dividing ridges, and road pockets."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from .config import (
    DX,
    REGION_KM2,
    RIDGE_CREST,
    RIDGE_DETOUR,
    RIDGE_KM2,
    RIDGE_OPEN_LEVELS,
    RIDGE_SHARE,
    RIDGE_WITHIN,
    ROUTE,
)
from .grid import Cell, blur, cdist, compass, disk_kernel, edt, log
from .routing import Router
from .terrain import Terrain, town_mask, village_mask

RidgeSplit = tuple[tuple[np.ndarray, np.ndarray], float, float, float, bool, int]


def ridge_sides(T: Terrain, R: Router, mk: np.ndarray) -> RidgeSplit | None:
    """Split a landmass along its dividing ridge: by crest line or by road lengths."""
    return ridge_spine(T, R, mk) or ridge_roads(T, R, mk)


def lowland_points(T: Terrain, m: np.ndarray, n: int, gap: float = 1000.0) -> list[Cell]:
    """Up to *n* gentle lowland cells of mask *m* (< 150 m, slope < 12 %), farthest-point order."""
    cand = np.argwhere(m & T.land & (T.slope < 0.12) & (T.h < 150) & (T.d_water >= 48))
    if not len(cand):
        return []
    pts = [cand[len(cand) // 2]]
    dmin = np.hypot(*(cand - pts[0]).T) * DX
    while len(pts) < n:
        k = int(np.argmax(dmin))
        if dmin[k] < gap:
            break
        pts.append(cand[k])
        dmin = np.minimum(dmin, np.hypot(*(cand - cand[k]).T) * DX)
    return [(int(p[0]), int(p[1])) for p in pts]


def ridge_open_level(
    T: Terrain,
    R: Router,
    A: np.ndarray,
    B: np.ndarray,
    crest: float,
    beyond: np.ndarray | None = None,
) -> int:
    """Measured openness of a dividing ridge (0 sealed .. 3 open) by road reachability."""
    span = np.ones(A.shape, bool) if beyond is None else ~beyond
    low = T.land & (T.h < min(150.0, 0.4 * crest)) & (T.slope < 0.12)     # lowland on each side, not the crest
    init = np.where(A & span & low & (edt(B) > 500), 0.0, np.inf)         # (not the border cells: a real crossing)
    tgt = B & span & low & (edt(A) > 500)

    def reach(ok: np.ndarray, grade: float) -> bool:
        return bool(np.isfinite(R.run_ok(init, ok, grade)[tgt]).any())

    if not reach(R.ok, ROUTE["grade"]):
        return 1 if reach(R.ok & span, 0.18) else 0
    over = reach(R.ok & span, ROUTE["grade"])
    round_ = reach(R.ok & (~span | (T.h <= max(60.0, 0.3 * crest))), ROUTE["grade"])
    return 3 if over and round_ else 2


def ridge_spine(T: Terrain, R: Router, mk: np.ndarray) -> RidgeSplit | None:
    """Split a landmass along the crest line of a long, narrow dividing ridge."""
    hs = blur(np.where(mk, T.h, 0.0), 150)
    top = float(hs[mk].max()) if mk.any() else 0.0
    if top < 2 * RIDGE_CREST:
        return None
    mi, mj = np.nonzero(mk)
    for frac in (0.45, 0.38, 0.32):          # lower passes split the band at 0.45: try lower contours
        hi = mk & (hs >= frac * top)
        lab, nl = ndimage.label(ndimage.binary_dilation(hi, disk_kernel(300).astype(bool)))
        if not nl:
            continue
        k = int(np.argmax(np.bincount(lab[hi], minlength=nl + 1)[1:])) + 1
        band = hi & (lab == k)
        ii, jj = np.nonzero(band)
        ci, cj = ii.mean(), jj.mean()
        w, vec = np.linalg.eigh(np.cov(np.vstack([ii - ci, jj - cj])))
        u, v = vec[:, 1], np.array([-vec[1, 1], vec[0, 1]])
        pr = ((ii - ci) * u[0] + (jj - cj) * u[1]) * DX
        pe = ((ii - ci) * v[0] + (jj - cj) * v[1]) * DX
        PR = ((mi - ci) * u[0] + (mj - cj) * u[1]) * DX
        PE = ((mi - ci) * v[0] + (mj - cj) * v[1]) * DX
        length = float(pr.max() - pr.min())
        if length >= max(5000.0, 0.35 * float(PR.max() - PR.min())) and length >= 6 * float(pe.std()):
            break
    else:
        return None
    edges = np.arange(pr.min(), pr.max() + 400.0, 400.0)
    idx = np.digitize(pr, edges)
    xs, ys, hc = [], [], []
    for b in range(1, len(edges)):
        sel = idx == b
        if sel.sum() >= 3:
            xs.append(float(pr[sel].mean()))
            ys.append(float(np.median(pe[sel])))
            hc.append(float(hs[ii[sel], jj[sel]].max()))
    if len(xs) < 6:
        return None
    xs_arr = np.array(xs)
    ys_arr = np.convolve(np.pad(ys, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    n_end = min(4, len(xs_arr) - 1)                              # end tangents over the last ~1.5 km
    s0 = (ys_arr[n_end] - ys_arr[0]) / max(xs_arr[n_end] - xs_arr[0], 1.0)
    s1 = (ys_arr[-1] - ys_arr[-1 - n_end]) / max(xs_arr[-1] - xs_arr[-1 - n_end], 1.0)
    f = np.interp(PR, xs_arr, ys_arr)
    f = np.where(
        PR < xs_arr[0],
        ys_arr[0] + s0 * (PR - xs_arr[0]),
        np.where(PR > xs_arr[-1], ys_arr[-1] + s1 * (PR - xs_arr[-1]), f),
    )
    A = np.zeros(mk.shape, bool)
    A[mi[PE > f], mj[PE > f]] = True
    B = mk & ~A
    beyond = np.zeros(mk.shape, bool)                        # past the crest's ends (the way round):
    beyond[mi[(PR < pr.min()) | (PR > pr.max())], mj[(PR < pr.min()) | (PR > pr.max())]] = True
    if beyond.any():                                         # the side nearer by road, not the line
        la = R.run(np.where(A & ~beyond, 0.0, np.inf), mode="road")[1]
        lb = R.run(np.where(B & ~beyond, 0.0, np.inf), mode="road")[1]
        A = (A & ~beyond) | (beyond & np.where(np.isfinite(la) | np.isfinite(lb), la < lb, A))
        B = mk & ~A
    if min(A.sum(), B.sum()) < max(REGION_KM2 * 1e6 / (DX * DX), RIDGE_SHARE * mk.sum()):
        return None
    mid = np.zeros(mk.shape, bool)                            # lowland facing the middle of the ridge
    inner = (PR > pr.min() + 0.15 * length) & (PR < pr.max() - 0.15 * length) & (np.abs(PE - f) <= 4000)
    mid[mi[inner], mj[inner]] = True
    pa, pb = lowland_points(T, A & mid, 8), lowland_points(T, B & mid, 8)
    if len(pa) < 2 or len(pb) < 2:
        return None
    PB = np.array(pb)
    cross, within, road = [], [], False
    for c in pa:
        L = R.run(R.init_at([c]), mode="road")[1]
        for q, Lq in zip(pb, L[PB[:, 0], PB[:, 1]]):
            D = cdist(c, q)
            road |= bool(np.isfinite(Lq))
            if D <= 6000:
                cross.append(min(9.0, Lq / max(D, 1.0)) if np.isfinite(Lq) else 9.0)
        for q in pa:
            D = cdist(c, q)
            if 0 < D <= 6000 and np.isfinite(L[q]):
                within.append(L[q] / D)
    if not cross:
        return None
    dc, dw = float(np.median(cross)), float(np.median(within)) if within else 1.0
    crest = float(np.median(hc))
    if dc < RIDGE_DETOUR or crest < RIDGE_CREST:
        return None
    return (A, B), crest, dc, dw, road, ridge_open_level(T, R, A, B, crest, beyond)


def ridge_roads(T: Terrain, R: Router, mk: np.ndarray) -> RidgeSplit | None:
    """Split a landmass by road lengths alone when a high divide separates two sides."""
    pts = lowland_points(T, mk, 32)
    if len(pts) < 6:
        return None
    P_ = np.array(pts)
    L = np.full((len(pts), len(pts)), np.inf)
    for a, c in enumerate(pts):
        L[a] = R.run(R.init_at([tuple(c)]), mode="road")[1][P_[:, 0], P_[:, 1]]
    L = np.minimum(L, L.T)
    keep = np.isfinite(L).mean(1) >= 0.15    # (pockets roads hardly reach are no side of anything)
    pts, P_, L = [p for p, k in zip(pts, keep) if k], P_[keep], L[keep][:, keep]
    K = len(pts)
    if K < 6:
        return None
    S = np.hypot(P_[:, None, 0] - P_[None, :, 0], P_[:, None, 1] - P_[None, :, 1]) * DX
    d = np.where(np.isfinite(L), L / np.maximum(S, 1.0), 9.0).clip(1.0, 9.0)
    near = (S <= 6000) & ~np.eye(K, dtype=bool)
    best: tuple[tuple[float, float], int, int] | None = None
    for a in range(K):
        for b in range(a + 1, K):
            la = np.where(np.isfinite(L[:, a]), L[:, a], 1e9 + S[:, a])
            side = la <= np.where(np.isfinite(L[:, b]), L[:, b], 1e9 + S[:, b])
            if min(side.sum(), K - side.sum()) < max(3, 0.2 * K):
                continue
            cross, within = near & (side[:, None] != side[None, :]), near & (side[:, None] == side[None, :])
            if cross.any() and within.any():
                sc = (float(np.median(d[cross])), float(np.median(d[within])))
                if best is None or sc[0] - sc[1] > best[0][0] - best[0][1]:
                    best = (sc, a, b)
    if best is None or best[0][0] < RIDGE_DETOUR or best[0][1] > RIDGE_WITHIN:
        return None
    (dc, dw), a, b = best
    la = R.run(R.init_at([tuple(pts[a])]), mode="road")[1]
    lb = R.run(R.init_at([tuple(pts[b])]), mode="road")[1]
    A = mk & np.isfinite(la) & (la <= lb)
    B = mk & np.isfinite(lb) & (lb < la)
    if not (A.any() and B.any()):
        return None
    _, (ii, jj) = ndimage.distance_transform_edt(~(A | B), return_indices=True)
    rest = mk & ~A & ~B
    A |= rest & A[ii, jj]
    B = mk & ~A
    if min(A.sum(), B.sum()) < max(REGION_KM2 * 1e6 / (DX * DX), RIDGE_SHARE * mk.sum()):
        return None
    rim = ndimage.binary_dilation(A, structure=np.ones((3, 3))) & B
    crest = float(np.percentile(T.h[rim], 75)) if rim.any() else 0.0
    road = bool(np.isfinite(la[tuple(pts[b])]))                     # a road over the pass or round an end
    if crest < RIDGE_CREST:
        return None
    return (A, B), crest, dc, dw, road, ridge_open_level(T, R, A, B, crest)


def make_regions(T: Terrain, R: Router) -> None:
    """Partition landmasses into interaction regions and road units on *T*."""
    T.region = np.zeros(T.h.shape, np.int32)
    T.unit = T.mass_lab.astype(np.int64)
    T.ridges = {}                            # landmass -> dict(level, given, crest)
    T.reg = []
    cnt = np.bincount(T.mass_lab.ravel(), minlength=int(T.mass_lab.max()) + 1) * DX * DX / 1e6
    cnt[0] = 0
    big = int(np.argmax(cnt))
    ci, cj = T.nc / 2, T.nc / 2

    def add(mask: np.ndarray, kind: str, mass: int, name: str, crest: float = 0.0) -> None:
        ii, jj = np.nonzero(mask)
        T.reg.append(dict(
            id=len(T.reg) + 1, name=name, kind=kind, mass=mass, km2=float(mask.sum() * DX * DX / 1e6),
            centre=(int(ii.mean()), int(jj.mean())), mask=mask, crest=crest,
        ))
        assert T.region is not None
        T.region[mask] = len(T.reg)

    small = np.zeros(T.h.shape, bool)
    names: set[str] = set()
    for k in np.argsort(-cnt, kind="stable"):
        if cnt[k] <= 0:
            break
        mk = T.mass_lab == k
        if cnt[k] < REGION_KM2:
            small |= mk
            continue
        ii, jj = np.nonzero(mk)
        c = (ii.mean(), jj.mean())
        volc = T.volcano[mk].mean() >= 0.25
        name = (
            "main island" if k == big else "volcano island" if volc
            else f"{compass(c[0] - ci, c[1] - cj)} island"
        )
        if name in names:
            name += f" {len(T.reg) + 1}"
        names.add(name)
        split = (
            ridge_sides(T, R, mk)
            if T.theme == "islands" and cnt[k] >= RIDGE_KM2 and (k == big or not volc)
            else None
        )
        if split is None:
            add(mk, "volcano" if volc else "island", int(k), name)
            continue
        (A, B), crest, dc, dw, road, level = split
        info = (T.settings.get("ridge") or {}) if k == big else {}   # the generator's record: logged only,
        given = info.get("open_level")                                 # the router decides (no grade is
        T.ridges[int(k)] = dict(level=level, given=given, crest=crest)  # guaranteed)
        for side in (A, B):
            si, sj = np.nonzero(side)
            add(side, "side", int(k), f"{name} {compass(si.mean() - c[0], sj.mean() - c[1])} side", crest)
        T.unit[B] = int(T.unit.max()) + 1    # two road units: one street MST edge between them at most
        log(
            f"  {name}: dividing ridge (crest ~{crest:.0f} m) - road / straight across {dc:.1f}, within {dw:.1f}"
            + ("" if road else "; no road (grade <= 10 %) over or round it")
            + f"; open level {level} ({RIDGE_OPEN_LEVELS[level]}, by our roads at <= 10 % / 18 %"
            + (f"; settings.json: open_level {given}" if given is not None else "")
            + "".join(f", {key} {val}" for key, val in info.items() if "grade" in key or "way_round" in key) + ")"
            + ("; no road over or round it: one street edge crosses it by design (ridge link), supply by ship"
               if level <= 1 else "")
        )
    if small.any():
        add(small, "islets", 0, "islets")
    pocket = road_pockets(T, R)              # road units: landmass x ridge side x road pocket
    key = np.where(T.wet, -1, T.unit.astype(np.int64) * 1000 + pocket)
    _, inv = np.unique(key.ravel(), return_inverse=True)
    T.unit = np.where(T.wet, 0, inv.reshape(key.shape) + 1)
    u = np.bincount(T.unit.ravel())
    u[0] = 0
    T.main_unit = int(np.argmax(u))
    for r in T.reg:
        r["worth"] = r["kind"] != "islets" and r["km2"] >= REGION_KM2
    log("  interaction regions: " + "; ".join(f"{r['name']} {r['km2']:.1f} km^2" for r in T.reg))


def road_pockets(T: Terrain, R: Router) -> np.ndarray:
    """Road pockets: land a road (grade <= 10 %, short bridges) reaches from a town/village footprint."""
    fp = ((town_mask(T, 400, 600, 84, True) | village_mask(T, True)) & T.main).astype(bool)
    pocket = np.zeros(T.h.shape, np.int64)
    todo, k, sizes = fp.copy(), 0, {}
    while todo.any() and k < 60:
        c = np.unravel_index(int(np.argmax(todo)), todo.shape)
        reach = np.isfinite(R.run(R.init_at([c]), mode="road")[1]) & ~T.wet & (pocket == 0)
        reach[c] = True
        k += 1
        pocket[reach] = k
        sizes[k] = float((reach & fp).sum() * DX * DX / 1e6)
        todo &= ~reach
    for q, a in sizes.items():
        if a < 0.3:
            pocket[pocket == q] = 0
    big = [q for q, a in sizes.items() if a >= 0.3]
    if not big:
        return np.zeros(T.h.shape, np.int64)
    _, (ii, jj) = ndimage.distance_transform_edt(pocket == 0, return_indices=True)
    pocket = np.where(pocket > 0, pocket, pocket[ii, jj])
    if len(big) > 1:
        log(
            f"  road pockets (land roads at grade <= 10 % join; a landmass may hold several): {len(big)}, footprint km^2 "
            + ", ".join(f"{sizes[q]:.1f}" for q in big)
        )
    return pocket


def region_of(T: Terrain, c: Cell) -> dict[str, Any] | None:
    """Region dict of a cell (water industries: None = the sea)."""
    k = int(T.region[c]) if T.region is not None else 0
    return T.reg[k - 1] if k > 0 else None
