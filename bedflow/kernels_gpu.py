"""Loops of the flow solver on an NVIDIA GPU (CuPy). Same functions and same fields as kernels_cpu.py."""
import warnings

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")             # CuPy from pip warns when no CUDA toolkit is installed; it has its own
    import cupy as cp

xp = cp
to_numpy = cp.asnumpy

# one work item per interior cell; c is its place in the flat field with ghost layers
CELL = """
    const int t = i;
    const int ix = t / (ny * nz), iy = (t / nz) % ny, iz = t % nz;
    const int sy = nz + 2, sx = (ny + 2) * (nz + 2);
    const int c = (ix + 1) * sx + (iy + 1) * sy + iz + 1;
"""
SIZES = "int32 nx, int32 ny, int32 nz, "


def _kernel(args, out, body, name):
    return cp.ElementwiseKernel(SIZES + args, out, CELL + body, name, no_return=True)


def _run(kernel, n, *args):
    kernel(*(np.int32(q) for q in n), *args, size=n[0] * n[1] * n[2])


_PREDICT = _kernel(
    "raw float64 U, raw float64 Co, raw float64 p, raw float64 opn, raw float64 X, raw float64 S, "
    "float64 g0, float64 g1, float64 g2, float64 visc, float64 h, float64 dt, float64 w1, float64 w0, int32 N",
    "raw float64 Uo, raw float64 C", """
    const int s[3] = {sx, sy, 1};
    const double g[3] = {g0, g1, g2};
    for (int a = 0; a < 3; ++a) {
        const int e = a * N + c, sa = s[a];
        const double u = U[e];
        double lap = 0.0, conv = 0.0;
        for (int b = 0; b < 3; ++b) {
            const int f = b * N + c, sb = s[b];
            const double up = U[e + sb], um = U[e - sb];
            lap += up + um - 2.0 * u;
            conv -= (U[f + sb] + U[f + sb - sa]) * (up + u) - (U[f] + U[f - sa]) * (u + um);
        }
        conv *= 0.25 / h;
        C[e] = conv;
        const double r = visc * (lap + S[e]) + w1 * conv + w0 * Co[e] - (p[c] - p[c - sa]) / h + g[a];
        Uo[e] = opn[e] * (u + dt * r) / (1.0 + dt * visc * X[e]);
    }""", "predict")

_DIVERGENCE = _kernel("raw float64 U, float64 h, int32 N", "raw float64 div", """
    div[c] = (U[c + sx] - U[c] + U[N + c + sy] - U[N + c] + U[2 * N + c + 1] - U[2 * N + c]) / h;""", "divergence")

# wraps around by itself, so q needs no ghost layers here
_APPLY = _kernel("raw float64 q, raw float64 opn, int32 N", "raw float64 Aq", """
    const double a = q[c];
    const int xm = ix > 0 ? c - sx : c + (nx - 1) * sx, xp = ix < nx - 1 ? c + sx : c - (nx - 1) * sx;
    const int ym = iy > 0 ? c - sy : c + (ny - 1) * sy, yp = iy < ny - 1 ? c + sy : c - (ny - 1) * sy;
    const int zm = iz > 0 ? c - 1 : c + nz - 1, zp = iz < nz - 1 ? c + 1 : c - nz + 1;
    Aq[c] = opn[c] * (a - q[xm]) + opn[c + sx] * (a - q[xp])
          + opn[N + c] * (a - q[ym]) + opn[N + c + sy] * (a - q[yp])
          + opn[2 * N + c] * (a - q[zm]) + opn[2 * N + c + 1] * (a - q[zp]);""", "apply_laplacian")

_CORRECT = _kernel("raw float64 phi, raw float64 opn, float64 w, int32 N", "raw float64 U, raw float64 p", """
    const double f = phi[c];
    U[c] -= w * opn[c] * (f - phi[c - sx]);
    U[N + c] -= w * opn[N + c] * (f - phi[c - sy]);
    U[2 * N + c] -= w * opn[2 * N + c] * (f - phi[c - 1]);
    p[c] += f;""", "correct")

_UPDATE = cp.ElementwiseKernel("float64 q, float64 Aq, float64 alpha", "float64 x, float64 r",
                               "x += alpha * q; r -= alpha * Aq;", "cg_update")
_DIRECTION = cp.ElementwiseKernel("float64 r, float64 minv, float64 beta", "float64 q",
                                  "q = minv * r + beta * q;", "cg_direction")
_SPEED = cp.ReductionKernel("float64 u, float64 v, float64 w", "float64 y", "fabs(u) + fabs(v) + fabs(w)",
                            "fmax(a, b)", "y = a", 0, "max_speed")


def wrap(a, nx, ny, nz):
    f = a.reshape(nx + 2, ny + 2, nz + 2)
    f[:, :, 0], f[:, :, -1] = f[:, :, -2], f[:, :, 1]
    f[:, 0], f[:, -1] = f[:, -2], f[:, 1]
    f[0], f[-1] = f[-2], f[1]


def predict(U, Uo, C, Co, p, opn, X, S, g, nu, h, dt, w1, w0, *n):
    _run(_PREDICT, n, U, Co, p, opn, X, S, *(float(q) for q in g), nu / h ** 2, h, dt, w1, w0,
         np.int32(p.size), Uo, C)


def divergence(U, div, h, *n):
    _run(_DIVERGENCE, n, U, h, np.int32(div.size), div)


def apply(q, Aq, opn, *n):
    _run(_APPLY, n, q, opn, np.int32(q.size), Aq)
    return float(cp.dot(q, Aq))                 # Aq is zero in the ghost layers


def cg_update(x, r, q, Aq, minv, alpha, *n):
    _UPDATE(q, Aq, alpha, x, r)
    return float(cp.dot(r, r * minv))


def cg_direction(q, r, minv, beta):
    _DIRECTION(r, minv, beta, q)


def correct(U, p, phi, opn, dt, h, *n):
    _run(_CORRECT, n, phi, opn, dt / h, np.int32(p.size), U, p)
    return float(_SPEED(U[0], U[1], U[2]))


def use_threads(size, threads=None):
    pass


_CARRY = cp.ElementwiseKernel(
    SIZES + "int32 layers, raw float64 Y, raw float64 u, raw float64 gas, raw float64 G, float64 Yin, float64 Yeq, "
    "float64 D, float64 h, float64 dt", "raw float64 Yo", """
    const int N = nz * layers, P = nx * ny * nz;
    const int c = i, k = c % N, row = c / N, ix = row / ny, iy = row % ny, f = row * nz + k % nz;
    const double y = Y[c], g = gas[f];
    double s = 0.0, t = 0.0, into = 0.0, mix = 0.0;
    for (int a = 0; a < 3; ++a) {
        int r[4], l[4];                                 // two cells down, one down, one up, two up
        for (int m = 0; m < 4; ++m) {
            const int o = m < 2 ? m - 2 : m - 1;
            r[m] = a == 0 ? ((ix + o + nx) % nx) * ny + iy : a == 1 ? ix * ny + (iy + o + ny) % ny : row;
            l[m] = a == 2 ? k + o : k;
        }
        double v[4], q[4];
        for (int m = 0; m < 4; ++m) {
            const bool in = l[m] >= 0 && l[m] < N;      // outside the domain counts as not gas: upwind there
            v[m] = in ? (double)Y[r[m] * N + l[m]] : 0.0;
            q[m] = in ? (double)gas[r[m] * nz + l[m] % nz] : 0.0;
        }
        if (l[1] < 0) v[1] = Yin;
        if (l[2] >= N) v[2] = y;
        const double lo = u[a * P + f], hi = u[a * P + r[2] * nz + l[2] % nz];
        double e;
        if (lo > 0.0) { e = face(v[0], v[1], y, q[0], q[1], g); into += lo; mix += lo * e; }
        else e = face(v[2], y, v[1], q[2], g, q[1]);
        s += lo * e;
        if (hi > 0.0) e = face(v[1], y, v[2], q[1], g, q[2]);
        else { e = face(v[3], v[2], y, q[3], q[2], g); into -= hi; mix -= hi * e; }
        s -= hi * e;
        t += q[1] * (v[1] - y) + q[2] * (v[2] - y);
    }
    if (g > 0.0) Yo[c] = (y + dt * (s / h + D / (h * h) * t + G[c] * Yeq)) / (1.0 + dt * G[c]);
    else Yo[c] = into > 0.0 ? y + 0.8 * (mix / into - y) : y;       // see kernels_cpu.carry
    """, "carry", no_return=True, preamble="""
    __device__ inline double face(double uu, double up, double dn, double guu, double gup, double gdn) {
        if (gup * gdn == 0.0) return up;
        if (guu == 0.0) return 0.5 * (up + dn);
        const double a = up - uu, b = dn - up;
        return a * b > 0.0 ? up + a * b / (a + b) : up;
    }""")


def carry(Y, Yo, u, gas, G, Yin, Yeq, D, h, dt, nx, ny, nz, layers):
    _CARRY(np.int32(nx), np.int32(ny), np.int32(nz), np.int32(layers), Y, u, gas, G, float(Yin), float(Yeq),
           D, h, dt, Yo, size=Y.size)
