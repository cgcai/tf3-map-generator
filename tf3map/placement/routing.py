"""Road/ship routing, Euclidean street MST, and edge/network connectivity checks."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import ndimage

from .config import DX, HILLS, KARST, MESA, RANGE, RIDGE_OPEN_LEVELS, ROUTE
from .grid import Cell, cdist, window
from .kernels import _dijkstra
from .terrain import Terrain


class Router:
    """Road routes (grade <= 10 %, short bridges, no tunnels) and chain
    routes (roads that pay for the range and hills, plus the sea by ship)."""

    def __init__(self, T: Terrain) -> None:
        self.T: Terrain = T
        self.h: np.ndarray = T.h.astype(np.float64)
        self.ok: np.ndarray = T.h > 0.25
        self.one: np.ndarray = np.ones(T.h.shape)
        z = T.zone
        self.chain_mult: np.ndarray = np.select(
            [z == RANGE, z == HILLS, z == KARST, z == MESA], [1.6, 1.15, 1.1, 1.3], 1.0,
        )
        self.no: np.ndarray = np.zeros(T.h.shape, np.bool_)
        self.zero: np.ndarray = np.zeros(T.h.shape)
        self.shore: np.ndarray = self.ok & ndimage.binary_dilation(T.wet, structure=np.ones((3, 3)))
        self.ship: bool = T.theme == "islands" or len(T.masses) > 1     # chain legs by ship between landmasses
        self._cache: dict[tuple[tuple[Cell, ...], tuple[Cell, ...]], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.calls: int = 0

    def run(
        self,
        init: np.ndarray,
        init_len: np.ndarray | None = None,
        mode: str = "road",
        target: int = -1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run Dijkstra/A* in ``"road"``, ``"chain"``, or ``"sea"`` mode."""
        self.calls += 1
        if init_len is None:
            init_len = np.zeros(init.shape)
        if mode == "sea":
            return _dijkstra(
                self.zero, self.T.wet, self.no, self.one, init, init_len, DX, 1e9, 0.0, 0.0, 1.0,
                0.0, 0.0, target, 1.0,
            )
        mult, kg = (self.one, ROUTE["kg"]) if mode == "road" else (self.chain_mult, 1.0)
        return _dijkstra(
            self.h, self.ok, self.T.wet, mult, init, init_len, DX, ROUTE["grade"], kg,
            ROUTE["bridge"], ROUTE["bridge_cost"], ROUTE["low_bank"], ROUTE["low_pen"], target,
            1.0 if mode == "road" else 0.0,
        )

    def run_ok(self, init: np.ndarray, ok: np.ndarray, grade: float) -> np.ndarray:
        """Road lengths (m) from *init* over the cells *ok* at grade <= *grade*."""
        self.calls += 1
        return _dijkstra(
            self.h, ok, self.T.wet, self.one, init, np.zeros(init.shape), DX, grade, ROUTE["kg"],
            ROUTE["bridge"], ROUTE["bridge_cost"], ROUTE["low_bank"], ROUTE["low_pen"], -1, 1.0,
        )[1]

    def init_at(self, cells: Sequence[Cell], r_m: float = 0.0) -> np.ndarray:
        """Init cost 0 at *cells* (or the passable cells within *r_m*)."""
        init = np.full(self.T.h.shape, np.inf)
        for i, j in cells:
            if r_m:
                sl, d2 = window(init.shape, i, j, int(r_m / DX) + 1)
                init[sl][(d2 <= r_m * r_m) & self.ok[sl]] = 0.0
            init[i, j] = 0.0
        return init

    def land_route(self, a: Cell, b: Cell) -> float:
        """Length (m) of the road route between cells *a* and *b* with no bridge at all."""
        self.calls += 1
        init = self.init_at([a], 48.0)
        return float(_dijkstra(
            self.h, self.ok, self.T.wet, self.one, init, np.zeros(init.shape), DX, ROUTE["grade"],
            ROUTE["kg"], 0.0, ROUTE["bridge_cost"], ROUTE["low_bank"], ROUTE["low_pen"],
            b[0] * self.T.nc + b[1], 1.0,
        )[1][b])

    def route(self, a: Cell, b: Cell) -> dict[str, Any]:
        """Road route between cells *a* and *b*: length, bridges, path."""
        init = self.init_at([a], 48.0)
        cost, length, pred, _ = self.run(init, mode="road", target=b[0] * self.T.nc + b[1])
        L = float(length[b])
        path: list[Cell] = []
        br, low = 0.0, False
        if np.isfinite(L):
            u = b[0] * self.T.nc + b[1]
            while u >= 0:
                path.append(divmod(int(u), self.T.nc))
                u = pred[u]
            for p, q in zip(path, path[1:]):
                d = cdist(p, q)
                if d > 2.3 * DX:
                    br = max(br, d)
                    low |= min(self.h[p], self.h[q]) < ROUTE["low_bank"]
        return dict(length=L, path=path[::-1], bridge=br, low_bridge=low)

    def nb_min(
        self,
        val: np.ndarray,
        aux: Sequence[np.ndarray],
        mask: np.ndarray,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Per cell of *mask*: the smallest *val* among its 8 neighbours, and
        that neighbour's *aux* values (float lengths, int members)."""
        nc = self.T.nc

        def _empty_like(a: np.ndarray) -> np.ndarray:
            return np.zeros(val.shape) if a.dtype.kind == "f" else np.full(val.shape, -1, np.int64)

        best = np.full(val.shape, np.inf)
        out = [_empty_like(a) for a in aux]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                sl_d = np.s_[max(0, di):nc + min(0, di), max(0, dj):nc + min(0, dj)]
                sl_s = np.s_[max(0, -di):nc + min(0, -di), max(0, -dj):nc + min(0, -dj)]
                sc = np.full(val.shape, np.inf)
                sc[sl_s] = val[sl_d]
                m = mask & (sc < best)
                best[m] = sc[m]
                for a, o in zip(aux, out):
                    sh = _empty_like(a)
                    sh[sl_s] = a[sl_d]
                    o[m] = sh[m]
        return best, out

    def chain_field(
        self,
        land: Sequence[Cell],
        water: Sequence[Cell] = (),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Chain route field from industries at *land* cells and *water* cells:
        cost, length (m) and the member cell (flat index) each cell reaches first."""
        key = (tuple(sorted(land)), tuple(sorted(water)))
        if key in self._cache:
            return self._cache[key]
        nc = self.T.nc
        init = self.init_at(land)
        init_len = np.zeros(init.shape)
        member0 = np.full(init.shape, -1, np.int64)
        for i, j in land:
            member0[i, j] = i * nc + j
        if water:
            init_s = np.full(init.shape, np.inf)
            for i, j in water:
                init_s[i, j] = 0.0
            s_cost, s_len, _, s_src = self.run(init_s, mode="sea")
            best, (blen, bsrc) = self.nb_min(s_cost, (s_len, s_src.reshape(nc, nc)), self.shore)
            m = np.isfinite(best) & (best + ROUTE["landing"] < init)
            init[m] = best[m] + ROUTE["landing"]
            init_len[m] = blen[m] + DX
            member0[m] = bsrc[m]
        cost, length, _, src = self.run(init, init_len, mode="chain")
        member = np.where(src >= 0, member0.ravel()[np.maximum(src, 0)], -1).reshape(init.shape)
        if self.ship and land:
            cost, length, member = self.ship_legs(land, cost, length, member)
        out = (cost.astype(np.float32), length.astype(np.float32), member.astype(np.int64))
        self._cache[key] = out
        return out

    def ship_legs(
        self,
        land: Sequence[Cell],
        cost: np.ndarray,
        length: np.ndarray,
        member: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extend chain routes by ship to landmasses/units without a land member."""
        T, nc, lnd = self.T, self.T.nc, ROUTE["landing"]
        U = units(T)                         # (a ridge side no road crosses counts as a landmass)
        off = (U > 0) & ~np.isin(U, np.unique([U[c] for c in land]))
        if not off.any():
            return cost, length, member
        load = np.where(self.shore & ~off & np.isfinite(cost), cost, np.inf)
        s0, (l0, m0) = self.nb_min(load, (length, member), T.wet)    # loading: shore -> adjacent water
        if not np.isfinite(s0).any():
            return cost, length, member
        s_cost, s_len, _, s_src = self.run(np.where(np.isfinite(s0), s0 + lnd, np.inf), l0 + DX, mode="sea")
        s_mem = np.where(s_src >= 0, m0.ravel()[np.maximum(s_src, 0)], -1).reshape(nc, nc)
        best, (blen, bmem) = self.nb_min(s_cost, (s_len, s_mem), self.shore & off)
        c2, l2, _, src2 = self.run(np.where(np.isfinite(best), best + lnd, np.inf), blen + DX, mode="chain")
        m2 = np.where(src2 >= 0, bmem.ravel()[np.maximum(src2, 0)], -1).reshape(nc, nc)
        upd = off & (c2 < cost)
        return np.where(upd, c2, cost), np.where(upd, l2, length), np.where(upd, m2, member)


def prim_mst(pts: Sequence[Cell]) -> list[tuple[int, int]]:
    """Euclidean minimum spanning tree (Prim), edges ``(a, b)`` in build order."""
    n = len(pts)
    if n < 2:
        return []
    P = np.array(pts, float)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    inside = np.zeros(n, bool)
    inside[0] = True
    best, frm = D[0].copy(), np.zeros(n, int)
    edges: list[tuple[int, int]] = []
    for _ in range(n - 1):
        b = np.where(inside, np.inf, best)
        k = int(np.argmin(b))
        edges.append((int(frm[k]), k))
        inside[k] = True
        upd = D[k] < best
        best[upd], frm[upd] = D[k][upd], k
    return edges


def edge_check(T: Terrain, R: Router, a: Cell, b: Cell) -> dict[str, Any]:
    """Checks for one street connection between town cells *a* and *b*."""
    D = cdist(a, b)
    water, low = T.water_run(a, b)
    r = R.route(a, b)
    L = r["length"]
    why: list[str] = []
    wet_fail = water > ROUTE["water_max"] or (water > ROUTE["water_run"] and L > ROUTE["detour"] * D + 200)
    rnd = (
        T.theme == "islands" and wet_fail and water <= ROUTE["round_max"] and np.isfinite(L)
        and R.land_route(a, b) <= ROUTE["round_ratio"] * D
    )
    if not np.isfinite(L):
        why.append("no road route (grade <= 10 %, bridges <= 150 m)")
    elif L > ROUTE["ratio"] * D + ROUTE["slack"]:
        why.append(f"route {L / 1000:.1f} km > {ROUTE['ratio']} x straight + {ROUTE['slack'] / 1000:.0f} km")
    elif rnd:
        pass
    elif water > ROUTE["water_max"]:
        why.append(f"{water:.0f} m of water on the straight line")
    elif water > ROUTE["water_run"] and L > ROUTE["detour"] * D + 200:
        why.append(f"{water:.0f} m of water on the straight line and the road detours x{L / D:.2f}")
    ok = not why
    warn = (low and water >= 60) or r["low_bridge"] or water > ROUTE["water_run"]
    out: dict[str, Any] = dict(
        D=D, water=water, low=low, L=L, ratio=L / max(D, 1.0), ok=ok, warn=warn, why=why,
        path=r["path"], bridge=r["bridge"], low_bridge=r["low_bridge"],
    )
    if rnd and ok:
        out["round"] = True
    return out


def units(T: Terrain) -> np.ndarray:
    """Road units: landmasses, with a dividing ridge's two sides and road pockets split."""
    return T.unit if T.unit is not None else T.mass_lab


def link_check(T: Terrain, R: Router, a: Cell, b: Cell) -> dict[str, Any]:
    """``edge_check``, or a sea/ridge link between towns on different road units."""
    U = units(T)
    if U[a] == U[b]:
        return edge_check(T, R, a, b)
    if T.mass_lab[a] == T.mass_lab[b]:
        r = edge_check(T, R, a, b)
        r["cross"] = True
        if not r["ok"]:
            side = bool(T.region is not None and T.region[a] != T.region[b])
            lvl = (T.ridges or {}).get(int(T.mass_lab[a]), {}).get("level")
            design = side and lvl is not None and lvl <= 1
            what = (
                "ridge link (by design: open level %d, %s)" % (lvl, RIDGE_OPEN_LEVELS[lvl]) if design
                else "ridge link" if side else "no-road link (road pockets)"
            )
            r.update(
                sea=True, ridge=True, side_link=side, by_design=design,
                why=[what if design else f"{what}: " + "; ".join(r["why"])],
            )
        return r
    return dict(
        D=cdist(a, b), water=T.water_run(a, b)[0], low=False, L=np.inf, ratio=np.inf, ok=False, sea=True,
        warn=False, why=["sea link (towns on different landmasses)"], path=[], bridge=0.0, low_bridge=False,
    )


def mst_split(
    T: Terrain,
    cells: Sequence[Cell],
    res: Sequence[dict[str, Any]],
    edges: Sequence[tuple[int, int]],
) -> int:
    """Number of extra network components within road units (0 when every unit is connected)."""
    parent = list(range(len(cells)))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (a, b), r in zip(edges, res):
        if r["ok"]:
            parent[root(a)] = root(b)
    U = units(T)
    comps: dict[int, set[int]] = {}
    for k, c in enumerate(cells):
        comps.setdefault(int(U[c]), set()).add(root(k))
    return sum(len(v) - 1 for v in comps.values())


def mst_checks(
    T: Terrain,
    R: Router,
    cells: Sequence[Cell],
) -> tuple[list[tuple[int, int]], list[dict[str, Any]]]:
    """The editor's street MST over *cells* and each edge's check."""
    edges = prim_mst(cells)
    return edges, [link_check(T, R, cells[a], cells[b]) for a, b in edges]
