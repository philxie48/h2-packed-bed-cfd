"""Loops of the flow solver on the CPU (numba, parallel). kernels_gpu.py holds the same functions for the GPU.

Fields are flat arrays of (nx + 2)(ny + 2)(nz + 2) values: one periodic ghost layer around the box.
The `row` loops run in parallel over the grid lines along z.
"""
import numba
import numpy as np
from numba import njit, prange

xp = np
JIT = dict(parallel=True, fastmath=True, cache=True)


@njit(**JIT)
def wrap(a, nx, ny, nz):
    """Copy the periodic ghost layers of one flat field."""
    sy, sx = nz + 2, (ny + 2) * (nz + 2)
    for i in prange(1, nx + 1):
        for j in range(1, ny + 1):
            c = i * sx + j * sy
            a[c] = a[c + nz]
            a[c + nz + 1] = a[c + 1]
        for k in range(sy):
            a[i * sx + k] = a[i * sx + ny * sy + k]
            a[i * sx + (ny + 1) * sy + k] = a[i * sx + sy + k]
    for m in prange(sx):
        a[m] = a[nx * sx + m]
        a[(nx + 1) * sx + m] = a[sx + m]


@njit(**JIT)
def predict(U, Uo, C, Co, p, opn, X, S, g, nu, h, dt, w1, w0, nx, ny, nz):
    """Uo <- velocity before the projection, C <- convection term. Co holds the one of the last step."""
    sy, sx = nz + 2, (ny + 2) * (nz + 2)
    s = (sx, sy, 1)
    visc, q = nu / h ** 2, 0.25 / h
    for row in prange(nx * ny):
        c0 = (row // ny + 1) * sx + (row % ny + 1) * sy + 1
        for a in range(3):
            sa = s[a]
            ua, conv, new = U[a, c0:c0 + nz], C[a, c0:c0 + nz], Uo[a, c0:c0 + nz]
            conv[:] = 0.0
            new[:] = 0.0
            for b in range(3):
                sb = s[b]
                uap, uam = U[a, c0 + sb:c0 + sb + nz], U[a, c0 - sb:c0 - sb + nz]
                v, vm = U[b, c0:c0 + nz], U[b, c0 - sa:c0 - sa + nz]
                vp, vpm = U[b, c0 + sb:c0 + sb + nz], U[b, c0 + sb - sa:c0 + sb - sa + nz]
                for k in range(nz):
                    new[k] += visc * (uap[k] + uam[k] - 2.0 * ua[k])
                    conv[k] -= q * ((vp[k] + vpm[k]) * (uap[k] + ua[k]) - (v[k] + vm[k]) * (ua[k] + uam[k]))
            old, o = Co[a, c0:c0 + nz], opn[a, c0:c0 + nz]
            x, src = X[a, c0:c0 + nz], S[a, c0:c0 + nz]
            pc, pm = p[c0:c0 + nz], p[c0 - sa:c0 - sa + nz]
            for k in range(nz):
                r = new[k] + visc * src[k] + w1 * conv[k] + w0 * old[k] - (pc[k] - pm[k]) / h + g[a]
                new[k] = o[k] * (ua[k] + dt * r) / (1.0 + dt * visc * x[k])


@njit(**JIT)
def divergence(U, div, h, nx, ny, nz):
    sy, sx = nz + 2, (ny + 2) * (nz + 2)
    for row in prange(nx * ny):
        c0 = (row // ny + 1) * sx + (row % ny + 1) * sy + 1
        u, up = U[0, c0:c0 + nz], U[0, c0 + sx:c0 + sx + nz]
        v, vp = U[1, c0:c0 + nz], U[1, c0 + sy:c0 + sy + nz]
        w, d = U[2, c0:c0 + nz + 1], div[c0:c0 + nz]
        for k in range(nz):
            d[k] = (up[k] - u[k] + vp[k] - v[k] + w[k + 1] - w[k]) / h


@njit(**JIT)
def _apply(q, Aq, opn, nx, ny, nz):
    """Aq <- minus the undivided Laplacian of q through the open faces; returns q . Aq."""
    sy, sx = nz + 2, (ny + 2) * (nz + 2)
    tot = 0.0
    for row in prange(nx * ny):
        c0 = (row // ny + 1) * sx + (row % ny + 1) * sy + 1
        qc, out = q[c0:c0 + nz], Aq[c0:c0 + nz]
        ox, oxp, oy, oyp = (opn[0, c0:c0 + nz], opn[0, c0 + sx:c0 + sx + nz],
                            opn[1, c0:c0 + nz], opn[1, c0 + sy:c0 + sy + nz])
        oz = opn[2, c0:c0 + nz + 1]
        xm, xp, ym, yp = (q[c0 - sx:c0 - sx + nz], q[c0 + sx:c0 + sx + nz],
                          q[c0 - sy:c0 - sy + nz], q[c0 + sy:c0 + sy + nz])
        zm, zp = q[c0 - 1:c0 - 1 + nz], q[c0 + 1:c0 + 1 + nz]
        t = 0.0
        for k in range(nz):
            r = (ox[k] * (qc[k] - xm[k]) + oxp[k] * (qc[k] - xp[k]) + oy[k] * (qc[k] - ym[k])
                 + oyp[k] * (qc[k] - yp[k]) + oz[k] * (qc[k] - zm[k]) + oz[k + 1] * (qc[k] - zp[k]))
            out[k] = r
            t += r * qc[k]
        tot += t
    return tot


@njit(**JIT)
def cg_update(x, r, q, Aq, minv, alpha, nx, ny, nz):
    """x += alpha q, r -= alpha Aq; returns r . M^-1 r."""
    sy, sx = nz + 2, (ny + 2) * (nz + 2)
    rz = 0.0
    for row in prange(nx * ny):
        c0 = (row // ny + 1) * sx + (row % ny + 1) * sy + 1
        xc, rc, qc, ac, m = (x[c0:c0 + nz], r[c0:c0 + nz], q[c0:c0 + nz], Aq[c0:c0 + nz], minv[c0:c0 + nz])
        t = 0.0
        for k in range(nz):
            xc[k] += alpha * qc[k]
            rc[k] -= alpha * ac[k]
            t += rc[k] * rc[k] * m[k]
        rz += t
    return rz


@njit(**JIT)
def cg_direction(q, r, minv, beta):
    for c in prange(q.size):
        q[c] = minv[c] * r[c] + beta * q[c]


@njit(**JIT)
def correct(U, p, phi, opn, dt, h, nx, ny, nz):
    """Project the velocity with phi, add phi to the pressure; returns the largest |u|+|v|+|w|."""
    sy, sx = nz + 2, (ny + 2) * (nz + 2)
    s = (sx, sy, 1)
    top = 0.0
    for row in prange(nx * ny):
        c0 = (row // ny + 1) * sx + (row % ny + 1) * sy + 1
        f = phi[c0:c0 + nz]
        for a in range(3):
            u, o, fm = U[a, c0:c0 + nz], opn[a, c0:c0 + nz], phi[c0 - s[a]:c0 - s[a] + nz]
            for k in range(nz):
                u[k] -= dt / h * o[k] * (f[k] - fm[k])
        u, v, w, pc = U[0, c0:c0 + nz], U[1, c0:c0 + nz], U[2, c0:c0 + nz], p[c0:c0 + nz]
        t = 0.0
        for k in range(nz):
            pc[k] += f[k]
            t = max(t, abs(u[k]) + abs(v[k]) + abs(w[k]))
        top = max(top, t)
    return top

def apply(q, Aq, opn, *n):
    wrap(q, *n)
    return _apply(q, Aq, opn, *n)


def use_threads(size, threads=None):
    """More threads than this only wait for memory (measured on a 24-core laptop)."""
    best = 1 if size < 3e4 else 8 if size < 4e5 else 16
    numba.set_num_threads(min(threads or best, numba.config.NUMBA_NUM_THREADS))


def to_numpy(a):
    return a


@njit(inline="always")
def _face(uu, up, dn, guu, gup, gdn):
    """Y carried through a face. uu, up, dn: two cells upstream, upstream, downstream; g..: 1 if that cell is gas.

    Van Leer in the open gas; central next to a pellet, where no second upstream cell exists (upwind would smear
    the thin layer at the surface); upwind otherwise.
    """
    if gup * gdn == 0.0:
        return up
    if guu == 0.0:
        return 0.5 * (up + dn)
    a, b = up - uu, dn - up
    return up + a * b / (a + b) if a * b > 0.0 else up


@njit(**JIT)
def carry(Y, Yo, u, gas, G, Yin, Yeq, D, h, dt, nx, ny, nz, layers):
    """One step of the vapour equation: Yo <- Y. The domain is `layers` copies of the flow field along z."""
    N = nz * layers
    lap = D / h ** 2
    for m in prange(nx * ny):
        row = np.int64(m)                   # prange counts unsigned
        i, j = row // ny, row % ny
        c0 = row * N
        ip, im, ipp, imm = (i + 1) % nx, (i - 1) % nx, (i + 2) % nx, (i - 2) % nx
        jp, jm, jpp, jmm = (j + 1) % ny, (j - 1) % ny, (j + 2) % ny, (j - 2) % ny
        rows = (((imm * ny + j), (im * ny + j), (ip * ny + j), (ipp * ny + j)),
                ((i * ny + jmm), (i * ny + jm), (i * ny + jp), (i * ny + jpp)), (row, row, row, row))
        for k in range(N):
            kk = k % nz
            f = row * nz + kk
            y, g = Y[c0 + k], gas[f]
            s, t, into, mix = 0.0, 0.0, 0.0, 0.0
            for a in range(3):
                r2, r1, q1, q2 = rows[a]
                k2, k1, l1, l2 = (k - 2, k - 1, k + 1, k + 2) if a == 2 else (k, k, k, k)
                lo, hi = u[a, f], u[a, q1 * nz + l1 % nz]
                y1 = Y[r1 * N + k1] if k1 >= 0 else Yin
                y3 = Y[q1 * N + l1] if l1 < N else y
                # outside the domain counts as not gas: upwind there
                g1 = gas[r1 * nz + k1 % nz] if k1 >= 0 else 0.0
                g3 = gas[q1 * nz + l1 % nz] if l1 < N else 0.0
                if lo > 0.0:
                    e = k2 >= 0
                    v = _face(Y[r2 * N + k2] if e else y1, y1, y, gas[r2 * nz + k2 % nz] if e else 0.0, g1, g)
                    into += lo
                    mix += lo * v
                else:
                    v = _face(y3, y, y1, g3, g, g1)
                s += lo * v
                if hi > 0.0:
                    v = _face(y1, y, y3, g1, g, g3)
                else:
                    e = l2 < N
                    v = _face(Y[q2 * N + l2] if e else y3, y3, y, gas[q2 * nz + l2 % nz] if e else 0.0, g3, g)
                    into -= hi
                    mix -= hi * v
                s -= hi * v
                t += g1 * (y1 - y) + g3 * (y3 - y)
            if g > 0.0:
                Yo[c0 + k] = (y + dt * (s / h + lap * t + G[c0 + k] * Yeq)) / (1.0 + dt * G[c0 + k])
            else:
                # centre inside a pellet, but some gas slips through: it passes on the mixture that flows in
                Yo[c0 + k] = y + 0.8 * (mix / into - y) if into > 0.0 else y
