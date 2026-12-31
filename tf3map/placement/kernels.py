"""Numba kernels for placement: binary heap, Dijkstra/A* router, priority flood, drainage.

Intentionally separate from ``tf3map.kernels`` because these operate on the
16 m placement analysis grid with road-grade/bridge semantics and return
different drainage arrays.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

OFF_I = np.array([-1, 1, 0, 0, -1, -1, 1, 1, -2, -2, 2, 2, -1, -1, 1, 1], np.int64)
OFF_J = np.array([0, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -2, 2, -2, 2], np.int64)
OFF_D = np.hypot(OFF_I, OFF_J)


@njit(cache=True)
def _hpush(hk, hv, n, k, v):
    if n >= hk.size:
        nk = np.empty(hk.size * 2)
        nv = np.empty(hk.size * 2, np.int64)
        nk[:n] = hk[:n]
        nv[:n] = hv[:n]
        hk, hv = nk, nv
    i = n
    hk[i] = k
    hv[i] = v
    while i > 0:
        p = (i - 1) >> 1
        if hk[p] <= hk[i]:
            break
        hk[p], hk[i] = hk[i], hk[p]
        hv[p], hv[i] = hv[i], hv[p]
        i = p
    return hk, hv, n + 1


@njit(cache=True)
def _hpop(hk, hv, n):
    k, v = hk[0], hv[0]
    n -= 1
    hk[0] = hk[n]
    hv[0] = hv[n]
    i = 0
    while True:
        a = 2 * i + 1
        if a >= n:
            break
        b = a + 1
        c = b if b < n and hk[b] < hk[a] else a
        if hk[i] <= hk[c]:
            break
        hk[c], hk[i] = hk[i], hk[c]
        hv[c], hv[i] = hv[i], hv[c]
        i = c
    return k, v, n


@njit(cache=True)
def _dijkstra(h, ok, wet, mult, init, init_len, dx, gmax, kg, bmax, bmult, low_bank, low_pen, target, hw):
    """Multi-source Dijkstra (A* towards `target` with heuristic weight hw)
    over the cells `ok`, 16 directions, edge grade <= gmax; from a shore
    cell, straight bridges over `wet` cells up to bmax metres. Returns cost,
    length (m) of the cheapest route, predecessor and source cell."""
    ny, nx = h.shape
    N = ny * nx
    cost = np.full(N, np.inf)
    length = np.full(N, np.inf)
    pred = np.full(N, -1, np.int64)
    src = np.full(N, -1, np.int64)
    done = np.zeros(N, np.bool_)
    hk = np.empty(N + 64)
    hv = np.empty(N + 64, np.int64)
    n = 0
    ti, tj = 0, 0
    if target >= 0:
        ti, tj = target // nx, target % nx
    for k in range(N):
        i, j = k // nx, k % nx
        if init[i, j] < np.inf and ok[i, j]:
            cost[k] = init[i, j]
            length[k] = init_len[i, j]
            src[k] = k
            p = cost[k]
            if target >= 0:
                p += hw * dx * math.hypot(i - ti, j - tj)
            hk, hv, n = _hpush(hk, hv, n, p, k)
    while n > 0:
        p, u, n = _hpop(hk, hv, n)
        if done[u]:
            continue
        done[u] = True
        if u == target:
            break
        ui = u // nx
        uj = u - ui * nx
        cu = cost[u]
        hu = h[ui, uj]
        mu = mult[ui, uj]
        shore = False
        for q in range(16):
            di, dj = OFF_I[q], OFF_J[q]
            vi, vj = ui + di, uj + dj
            if vi < 0 or vi >= ny or vj < 0 or vj >= nx:
                continue
            if not ok[vi, vj]:
                if q < 8 and wet[vi, vj]:
                    shore = True
                continue
            if q >= 8:      # knight move: both cells it straddles must be passable
                ai, aj = ui + int(di / 2), uj + int(dj / 2)
                if not ok[ai, aj] or not ok[ui + di - int(di / 2), uj + dj - int(dj / 2)]:
                    continue
            v = vi * nx + vj
            if done[v]:
                continue
            L = OFF_D[q] * dx
            g = abs(h[vi, vj] - hu) / L
            if g > gmax:
                continue
            t = g / gmax
            c = cu + L * 0.5 * (mu + mult[vi, vj]) * (1.0 + kg * t * t)
            if c < cost[v]:
                cost[v] = c
                length[v] = length[u] + L
                pred[v] = u
                src[v] = src[u]
                p = c
                if target >= 0:
                    p += hw * dx * math.hypot(vi - ti, vj - tj)
                hk, hv, n = _hpush(hk, hv, n, p, v)
        if shore and bmax > 0:
            for q in range(16):
                di, dj = OFF_I[q], OFF_J[q]
                Lq = OFF_D[q] * dx
                s = 1
                while s * Lq <= bmax + 0.5 * dx:
                    vi, vj = ui + di * s, uj + dj * s
                    if vi < 0 or vi >= ny or vj < 0 or vj >= nx:
                        break
                    if ok[vi, vj]:
                        if s > 1:
                            v = vi * nx + vj
                            L = s * Lq
                            if not done[v] and abs(h[vi, vj] - hu) / L <= gmax:
                                c = cu + L * bmult
                                if min(hu, h[vi, vj]) < low_bank:
                                    c += low_pen
                                if c < cost[v]:
                                    cost[v] = c
                                    length[v] = length[u] + L
                                    pred[v] = u
                                    src[v] = src[u]
                                    p = c
                                    if target >= 0:
                                        p += hw * dx * math.hypot(vi - ti, vj - tj)
                                    hk, hv, n = _hpush(hk, hv, n, p, v)
                        break
                    if not wet[vi, vj]:
                        break
                    s += 1
    return cost.reshape((ny, nx)), length.reshape((ny, nx)), pred, src


@njit(cache=True)
def _flood(h, outlet):
    """Priority flood from the outlet cells: each cell drains to the
    neighbour it was flooded from (its lowest neighbour, pits filled).
    Returns receivers (-1 at outlets) and the processing order."""
    ny, nx = h.shape
    N = ny * nx
    rec = np.full(N, -1, np.int64)
    order = np.empty(N, np.int64)
    seen = np.zeros(N, np.bool_)
    hk = np.empty(N + 64)
    hv = np.empty(N + 64, np.int64)
    n = 0
    for k in range(N):
        if outlet[k // nx, k % nx]:
            seen[k] = True
            hk, hv, n = _hpush(hk, hv, n, h[k // nx, k % nx], k)
    m = 0
    while n > 0:
        f, u, n = _hpop(hk, hv, n)
        order[m] = u
        m += 1
        ui = u // nx
        uj = u - ui * nx
        for q in range(8):
            vi, vj = ui + OFF_I[q], uj + OFF_J[q]
            if 0 <= vi < ny and 0 <= vj < nx:
                v = vi * nx + vj
                if not seen[v]:
                    seen[v] = True
                    rec[v] = u
                    hk, hv, n = _hpush(hk, hv, n, max(h[vi, vj], f + 1e-5), v)
    return rec, order[:m]


@njit(cache=True)
def _accum(rec, order, w):
    """Accumulate weights *w* downstream along *rec* in reverse flood *order*."""
    a = w.copy()
    for k in range(order.size - 1, -1, -1):
        u = order[k]
        if rec[u] >= 0:
            a[rec[u]] += a[u]
    return a


@njit(cache=True)
def _drain(rec, order, sea, A):
    """Mouth cell (last cell before the sea) of every cell, and per cell the
    largest and second largest donor areas and the main donor."""
    N = rec.size
    mouth = np.full(N, -1, np.int64)
    for k in range(order.size):
        u = order[k]
        r = rec[u]
        if r < 0:
            continue
        mouth[u] = u if sea[r] else mouth[r]
    top1 = np.zeros(N)
    top2 = np.zeros(N)
    md = np.full(N, -1, np.int64)
    for u in range(N):
        r = rec[u]
        if r < 0:
            continue
        a = A[u]
        if a > top1[r]:
            top2[r] = top1[r]
            top1[r] = a
            md[r] = u
        elif a > top2[r]:
            top2[r] = a
    return mouth, top2, md
