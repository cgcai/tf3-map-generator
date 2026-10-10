"""Numba kernels: priority-flood, flow routing, landscape evolution,
hillslope processes, particle erosion and valley filling."""
import math

import numpy as np
from numba import njit, prange

DY = np.array([-1, -1, -1, 0, 0, 1, 1, 1], np.int64)
DX = np.array([-1, 0, 1, -1, 1, -1, 0, 1], np.int64)
DD = np.array([math.sqrt(2), 1.0, math.sqrt(2), 1.0, 1.0, math.sqrt(2), 1.0, math.sqrt(2)])
# half of a 16-direction chamfer mask (the cells before (0, 0) in raster order)
CY = np.array([0, -1, -1, -1, -1, -1, -2, -2], np.int64)
CX = np.array([-1, -1, 0, 1, -2, 2, -1, 1], np.int64)
CD = np.sqrt(CY.astype(np.float64) ** 2 + CX.astype(np.float64) ** 2)

@njit(cache=True)
def _push(hk, hi, size, key, idx):
    j = size
    hk[j] = key
    hi[j] = idx
    while j > 0:
        p = (j - 1) >> 1
        if hk[p] <= hk[j]:
            break
        tk = hk[p]; hk[p] = hk[j]; hk[j] = tk
        ti = hi[p]; hi[p] = hi[j]; hi[j] = ti
        j = p
    return size + 1

@njit(cache=True)
def _pop(hk, hi, size):
    key = hk[0]
    idx = hi[0]
    size -= 1
    hk[0] = hk[size]
    hi[0] = hi[size]
    j = 0
    while True:
        l = 2 * j + 1
        if l >= size:
            break
        m = l
        r = l + 1
        if r < size and hk[r] < hk[l]:
            m = r
        if hk[m] >= hk[j]:
            break
        tk = hk[m]; hk[m] = hk[j]; hk[j] = tk
        ti = hi[m]; hi[m] = hi[j]; hi[j] = ti
        j = m
    return key, idx, size

@njit(cache=True)
def priority_flood(h, ocean, ny, nx, eps):
    """Fill depressions (+eps gradient). Returns filled heights and a
    topological order in which every cell's downhill receiver comes first."""
    N = ny * nx
    hf = h.copy()
    visited = np.zeros(N, np.bool_)
    order = np.empty(N, np.int64)
    hk = np.empty(N, np.float64)
    hi = np.empty(N, np.int64)
    size = 0
    no = 0
    for c in range(N):
        if ocean[c]:
            visited[c] = True
    for c in range(N):
        if ocean[c]:
            y = c // nx
            x = c - y * nx
            edge = False
            for k in range(8):
                yy = y + DY[k]
                xx = x + DX[k]
                if yy >= 0 and yy < ny and xx >= 0 and xx < nx:
                    if not ocean[yy * nx + xx]:
                        edge = True
                        break
            if edge:
                size = _push(hk, hi, size, hf[c], c)
            else:
                order[no] = c
                no += 1
    while size > 0:
        key, c, size = _pop(hk, hi, size)
        order[no] = c
        no += 1
        y = c // nx
        x = c - y * nx
        for k in range(8):
            yy = y + DY[k]
            xx = x + DX[k]
            if yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                continue
            n = yy * nx + xx
            if visited[n]:
                continue
            visited[n] = True
            lo = hf[c] + eps * DD[k]
            if hf[n] < lo:
                hf[n] = lo
            size = _push(hk, hi, size, hf[n], n)
    return hf, order, no

@njit(cache=True)
def flow_routing(hf, ocean, order, ny, nx, dx):
    """Steepest-descent (D8) receivers and drainage area (m^2)."""
    N = ny * nx
    rcv = np.arange(N)
    dr = np.ones(N)
    for c in range(N):
        if ocean[c]:
            continue
        y = c // nx
        x = c - y * nx
        best = 0.0
        br = c
        bd = 1.0
        for k in range(8):
            yy = y + DY[k]
            xx = x + DX[k]
            if yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                continue
            n = yy * nx + xx
            s = (hf[c] - hf[n]) / DD[k]
            if s > best:
                best = s
                br = n
                bd = DD[k]
        rcv[c] = br
        dr[c] = bd * dx
    A = np.full(N, dx * dx)
    for j in range(N - 1, -1, -1):
        c = order[j]
        r = rcv[c]
        if r != c:
            A[r] += A[c]
    return rcv, dr, A

@njit(cache=True)
def flow_routing_random(hf, ocean, order, ny, nx, dx, p, seed):
    """As flow_routing, but each cell's receiver is drawn among its downslope
    neighbours with probability ~ slope^p (numba's RNG, seeded). With p = 1
    the expected step on a plane points along its gradient (within ~0.5 deg
    for any direction), while D8 snaps it to the nearest of 8 directions;
    redrawn every evolution step, channels average out the grid preference.
    Any downslope neighbour comes before the cell in `order`
    (priority_flood pops cells by non-decreasing filled height), so the
    implicit erosion solve stays valid."""
    np.random.seed(seed)
    N = ny * nx
    rcv = np.arange(N)
    dr = np.full(N, dx)
    w = np.empty(8)
    for c in range(N):
        if ocean[c]:
            dr[c] = 1.0
            continue
        y = c // nx
        x = c - y * nx
        tot = 0.0
        for k in range(8):
            w[k] = 0.0
            yy = y + DY[k]
            xx = x + DX[k]
            if yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                continue
            s = (hf[c] - hf[yy * nx + xx]) / DD[k]
            if s > 0.0:
                w[k] = s if p == 1.0 else s ** p
                tot += w[k]
        if tot <= 0.0:
            continue
        u = np.random.random() * tot
        kk = -1
        for k in range(8):
            if w[k] > 0.0:
                kk = k
                u -= w[k]
                if u < 0.0:
                    break
        rcv[c] = (y + DY[kk]) * nx + x + DX[kk]
        dr[c] = DD[kk] * dx
    A = np.full(N, dx * dx)
    for j in range(N - 1, -1, -1):
        c = order[j]
        r = rcv[c]
        if r != c:
            A[r] += A[c]
    return rcv, dr, A

@njit(cache=True)
def erode_deposit(h, fixed, order, rcv, dr, A, K, U, G, dt, m, a_c, cell_area, n_iter):
    """Implicit stream-power incision (n = 1) with sediment deposition, the
    'xi-q' model of Yuan et al. (2019):
        dh/dt = U - K A^m S + G Qs / A
    Qs is the sediment flux from upstream, so rivers leaving steep country
    drop their load where the gradient falls: alluvial fans, valley fills
    and flat floodplains. Qs depends on the new upstream heights, so the
    solve is repeated a few times (Gauss-Seidel). Cells draining less than
    a_c are hillslopes (no incision, still receive deposits)."""
    N = h.size
    h0 = h.copy()
    qin = np.zeros(N)
    for it in range(n_iter):
        if it > 0:
            # sediment flux of the current estimate, upstream -> downstream
            for j in range(N):
                qin[j] = 0.0
            for j in range(N - 1, -1, -1):
                c = order[j]
                if fixed[c]:
                    continue
                q = qin[c] + (U[c] * dt - (h[c] - h0[c])) * cell_area / dt
                r = rcv[c]
                if q > 0.0 and r != c:
                    qin[r] += q
        for j in range(N):
            c = order[j]
            if fixed[c]:
                continue
            r = rcv[c]
            gs = G[c] * cell_area / A[c]
            dep = G[c] * dt * qin[c] / A[c]
            F = 0.0
            if r != c and A[c] >= a_c:
                F = K[c] * dt * A[c] ** m / dr[c]
            h[c] = ((h0[c] + U[c] * dt) * (1.0 + gs) + dep + F * h[r]) / (1.0 + F + gs)

@njit(cache=True)
def hand(h, order, rcv, A, a_ch):
    """Height above the nearest drainage: each cell's height minus that of
    the first cell downstream (itself included) draining at least a_ch
    (m^2), or of the outlet. order: receivers first (priority_flood)."""
    n = h.size
    base = np.empty(n)
    for j in range(n):
        c = order[j]
        r = rcv[c]
        if r == c or A[c] >= a_ch:
            base[c] = h[c]
        else:
            base[c] = base[r]
    return h - base


@njit(cache=True)
def slope_limit(h, fixed, s_c, dx):
    """Threshold hillslopes: h(x) <= h(y) + s_c * |x - y| for all y, i.e. no
    slope steeper than s_c (m/m) in any direction. Material above that fails
    (landslides). Two-pass chamfer sweep with 16 directions, so the result is
    close to isotropic and leaves no D8 facets."""
    ny, nx = h.shape
    for rep in range(2):
        for y in range(ny):
            for x in range(nx):
                if fixed[y, x]:
                    continue
                best = h[y, x]
                sc = s_c[y, x] * dx
                for k in range(8):
                    yy = y + CY[k]
                    xx = x + CX[k]
                    if yy >= 0 and xx >= 0 and xx < nx:
                        v = h[yy, xx] + sc * CD[k]
                        if v < best:
                            best = v
                h[y, x] = best
        for y in range(ny - 1, -1, -1):
            for x in range(nx - 1, -1, -1):
                if fixed[y, x]:
                    continue
                best = h[y, x]
                sc = s_c[y, x] * dx
                for k in range(8):
                    yy = y - CY[k]
                    xx = x - CX[k]
                    if yy < ny and xx >= 0 and xx < nx:
                        v = h[yy, xx] + sc * CD[k]
                        if v < best:
                            best = v
                h[y, x] = best

@njit(cache=True, parallel=True)
def face_edge_bounds(h, s_cap, dx):
    """Per-edge height-step bounds that hold every triangle face at most
    s_cap steep. A 2x2 cell's four right triangles (both diagonals) have
    the gradients (x step, y step) for each of its two x-edges and two
    y-edges, so the faces are capped iff max|x step|^2 + max|y step|^2 <=
    C^2 (C = cap * dx, the smallest cap at the cell's corners). Each cell
    splits C^2 between its x- and y-edges: in proportion to its current
    steps if it is too steep, else its current steps plus half the slack
    each. Returns Lx (ny, nx - 1) for x-edges, Ly (ny - 1, nx) for y-edges
    (the smaller bound of the two cells sharing an edge)."""
    ny, nx = h.shape
    qx = np.empty((ny - 1, nx - 1))
    qy = np.empty((ny - 1, nx - 1))
    for y in prange(ny - 1):
        for x in range(nx - 1):
            s = min(min(s_cap[y, x], s_cap[y, x + 1]), min(s_cap[y + 1, x], s_cap[y + 1, x + 1]))
            C2 = (s * dx) ** 2
            X = max(abs(h[y, x + 1] - h[y, x]), abs(h[y + 1, x + 1] - h[y + 1, x]))
            Y = max(abs(h[y + 1, x] - h[y, x]), abs(h[y + 1, x + 1] - h[y, x + 1]))
            g2 = X * X + Y * Y
            if g2 > C2:
                f = math.sqrt(C2 / g2)
                qx[y, x] = X * f
                qy[y, x] = Y * f
            else:
                sl = 0.5 * (C2 - g2)
                qx[y, x] = math.sqrt(X * X + sl)
                qy[y, x] = math.sqrt(Y * Y + sl)
    Lx = np.empty((ny, nx - 1))
    Ly = np.empty((ny - 1, nx))
    for y in prange(ny):
        for x in range(nx - 1):
            v = qx[y - 1, x] if y > 0 else np.inf
            if y < ny - 1 and qx[y, x] < v:
                v = qx[y, x]
            Lx[y, x] = v
    for y in prange(ny - 1):
        for x in range(nx):
            v = qy[y, x - 1] if x > 0 else np.inf
            if x < nx - 1 and qy[y, x] < v:
                v = qy[y, x]
            Ly[y, x] = v
    return Lx, Ly

@njit(cache=True)
def edge_clamp_sweep(h, Lx, Ly, order):
    """One fast-sweeping pass of h(v) <= h(u) + L(u, v) over the 4-neighbour
    edges (bounds from face_edge_bounds), in one of 4 raster orders; only
    lowers. Repeated over the 4 orders it converges to the largest surface
    below h within the bounds (unique: the bounds are fixed, so the
    shortest-path structure holds). Returns the number of cells lowered."""
    ny, nx = h.shape
    n = 0
    for yi in range(ny):
        y = yi if order < 2 else ny - 1 - yi
        for xi in range(nx):
            x = xi if order % 2 == 0 else nx - 1 - xi
            v = h[y, x]
            b = v
            if x > 0:
                b = min(b, h[y, x - 1] + Lx[y, x - 1])
            if x < nx - 1:
                b = min(b, h[y, x + 1] + Lx[y, x])
            if y > 0:
                b = min(b, h[y - 1, x] + Ly[y - 1, x])
            if y < ny - 1:
                b = min(b, h[y + 1, x] + Ly[y, x])
            if b < v:
                h[y, x] = b
                n += 1
    return n

@njit(cache=True, parallel=True)
def diffuse(h2, fixed2, coef, nsub):
    """Explicit linear hillslope diffusion with a per-cell coefficient
    (kd dt / dx^2 / nsub); fixed cells are held."""
    ny, nx = h2.shape
    tmp = np.empty_like(h2)
    for s in range(nsub):
        for y in prange(ny):
            ym = y - 1 if y > 0 else 0
            yp = y + 1 if y < ny - 1 else ny - 1
            for x in range(nx):
                if fixed2[y, x]:
                    tmp[y, x] = h2[y, x]
                    continue
                xm = x - 1 if x > 0 else 0
                xp = x + 1 if x < nx - 1 else nx - 1
                lap = h2[ym, x] + h2[yp, x] + h2[y, xm] + h2[y, xp] - 4.0 * h2[y, x]
                tmp[y, x] = h2[y, x] + coef[y, x] * lap
        for y in prange(ny):
            for x in range(nx):
                h2[y, x] = tmp[y, x]

@njit(cache=True)
def thermal(h, ocean, talus, rate, iters):
    """Talus/thermal erosion: slopes steeper than `talus` (m per pixel)
    shed material downhill."""
    ny, nx = h.shape
    delta = np.zeros_like(h)
    for it in range(iters):
        for y in range(ny):
            for x in range(nx):
                delta[y, x] = 0.0
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                if ocean[y, x]:
                    continue
                hc = h[y, x]
                dmax = 0.0
                dtot = 0.0
                for k in range(8):
                    d = hc - h[y + DY[k], x + DX[k]] - talus * DD[k]
                    if d > 0.0:
                        dtot += d
                        if d > dmax:
                            dmax = d
                if dmax <= 0.0:
                    continue
                move = rate * dmax * 0.5
                for k in range(8):
                    d = hc - h[y + DY[k], x + DX[k]] - talus * DD[k]
                    if d > 0.0:
                        delta[y + DY[k], x + DX[k]] += move * d / dtot
                delta[y, x] -= move
        for y in range(ny):
            for x in range(nx):
                h[y, x] += delta[y, x]

@njit(cache=True)
def hydraulic(h, ocean, n_drops, seed, max_steps, inertia, capacity, min_slope,
              erode, deposit, evap, gravity, bdy, bdx, bw):
    """Particle (droplet) hydraulic erosion on normalised heights."""
    np.random.seed(seed)
    ny, nx = h.shape
    nb = bdy.size
    for d in range(n_drops):
        x = np.random.random() * (nx - 2)
        y = np.random.random() * (ny - 2)
        if ocean[int(y), int(x)]:
            continue
        dirx = 0.0
        diry = 0.0
        speed = 1.0
        water = 1.0
        sed = 0.0
        for step in range(max_steps):
            ix = int(x)
            iy = int(y)
            fx = x - ix
            fy = y - iy
            h00 = h[iy, ix]
            h10 = h[iy, ix + 1]
            h01 = h[iy + 1, ix]
            h11 = h[iy + 1, ix + 1]
            gx = (h10 - h00) * (1 - fy) + (h11 - h01) * fy
            gy = (h01 - h00) * (1 - fx) + (h11 - h10) * fx
            hcur = h00 * (1 - fx) * (1 - fy) + h10 * fx * (1 - fy) + h01 * (1 - fx) * fy + h11 * fx * fy
            dirx = dirx * inertia - gx * (1 - inertia)
            diry = diry * inertia - gy * (1 - inertia)
            ln = math.sqrt(dirx * dirx + diry * diry)
            if ln < 1e-12:
                break
            dirx /= ln
            diry /= ln
            nxp = x + dirx
            nyp = y + diry
            if nxp < 0 or nyp < 0 or nxp >= nx - 1 or nyp >= ny - 1:
                break
            jx = int(nxp)
            jy = int(nyp)
            if ocean[jy, jx]:
                break  # sediment is lost to the sea
            gfx = nxp - jx
            gfy = nyp - jy
            hnew = (h[jy, jx] * (1 - gfx) * (1 - gfy) + h[jy, jx + 1] * gfx * (1 - gfy)
                    + h[jy + 1, jx] * (1 - gfx) * gfy + h[jy + 1, jx + 1] * gfx * gfy)
            dh = hnew - hcur
            cap = max(-dh, min_slope) * speed * water * capacity
            if sed > cap or dh > 0:
                if dh > 0:
                    amt = min(dh, sed)
                else:
                    amt = (sed - cap) * deposit
                sed -= amt
                h[iy, ix] += amt * (1 - fx) * (1 - fy)
                h[iy, ix + 1] += amt * fx * (1 - fy)
                h[iy + 1, ix] += amt * (1 - fx) * fy
                h[iy + 1, ix + 1] += amt * fx * fy
            else:
                amt = min((cap - sed) * erode, -dh)
                for b in range(nb):
                    yy = iy + bdy[b]
                    xx = ix + bdx[b]
                    if yy >= 0 and yy < ny and xx >= 0 and xx < nx:
                        h[yy, xx] -= amt * bw[b]
                sed += amt
            speed = math.sqrt(max(0.0, speed * speed - dh * gravity))
            water *= (1 - evap)
            x = nxp
            y = nyp

@njit(cache=True)
def main_donor(rcv, A):
    """For every cell, the upstream neighbour with the largest drainage area."""
    N = rcv.size
    best = np.full(N, -1, np.int64)
    bA = np.zeros(N)
    for c in range(N):
        r = rcv[c]
        if r != c and A[c] > bA[r]:
            bA[r] = A[c]
            best[r] = c
    return best

@njit(cache=True)
def valley_fill(h, ocean, order, rcv, A, dcap, a_min, d_coef, d_exp, d_max, blend):
    """Alluvial valley floors. Every channel (A >= a_min) is backfilled by a
    depth d = d_coef (A / 1 km^2)^d_exp (<= d_max), held non-increasing
    downstream, and capped per cell by dcap. Every cell that drains into that channel and lies below the
    fill level is raised to it, so the floor is flat across and its width
    follows the valley shape (wide in open valleys, narrow in gorges, and
    the fill backs up into tributaries). Above the level, a concave
    footslope blends the hillside into the floor over `blend` x d."""
    N = h.size
    lvl = np.full(N, -1e30)
    for j in range(N):
        c = order[j]
        if ocean[c] or A[c] < a_min:
            continue
        d = min(d_coef * (A[c] / 1e6) ** d_exp, d_max, dcap[c])
        L = h[c] + d
        r = rcv[c]
        if r != c and lvl[r] > L:
            L = lvl[r]
        lvl[c] = L
    ref = np.full(N, -1, np.int64)
    for j in range(N):
        c = order[j]
        if ocean[c]:
            continue
        if A[c] >= a_min:
            ref[c] = c
        else:
            r = rcv[c]
            if r != c:
                ref[c] = ref[r]
    out = h.copy()
    filled = np.zeros(N)
    for c in range(N):
        k = ref[c]
        if k < 0 or ocean[c]:
            continue
        L = lvl[k]
        d = L - h[k]
        if d <= 0.0:
            continue
        if h[c] <= L:
            out[c] = L
            filled[c] = 1.0
        else:
            t = (h[c] - h[k]) / d - 1.0   # height above the floor, in units of d
            if t < blend:
                u = t / blend
                w = u * u * (3.0 - 2.0 * u)
                out[c] = L + (h[c] - L) * (0.35 + 0.65 * w)
                filled[c] = 1.0 - w
    return out, filled
