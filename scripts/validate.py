"""Check the in-house solver against known flows; writes results/validation.json.

    python scripts/validate.py [--gpu] [--only channel vortex cavity arrays sphere]

channel   plane Poiseuille flow, walls between the grid planes      exact solution
vortex    decaying Taylor-Green vortex                              exact solution
cavity    lid-driven cavity, Re 100 and 1000                        Ghia, Ghia & Shin (1982), Table I
arrays    creeping flow through simple cubic arrays of spheres      Sangani & Acrivos (1982), see ARRAYS
sphere    one sphere in a uniform stream, Re 10 to 100              standard drag curve (Clift, Grace & Weber 1978)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bedflow.correlations import standard_drag              # noqa: E402
from bedflow.navier_stokes import Flow                      # noqa: E402

# u on the vertical centre line of the cavity (y, Re 100, Re 1000)
GHIA = np.array([
    (0.9766, 0.84123, 0.65928), (0.9688, 0.78871, 0.57492), (0.9609, 0.73722, 0.51117), (0.9531, 0.68717, 0.46604),
    (0.8516, 0.23151, 0.33304), (0.7344, 0.00332, 0.18719), (0.6172, -0.13641, 0.05702), (0.5000, -0.20581, -0.06080),
    (0.4531, -0.21090, -0.10648), (0.2813, -0.15662, -0.27805), (0.1719, -0.10150, -0.38289), (0.1016, -0.06434, -0.29730),
    (0.0703, -0.04775, -0.22220), (0.0625, -0.04192, -0.20196), (0.0547, -0.03717, -0.18109)])

# Drag of a simple cubic array over the Stokes drag 3 pi mu d U (U: superficial velocity, pressure gradient
# included), by diameter / spacing. Bogner, Mohanty & Ruede (2015, arXiv:1401.2025, Table 1) print their own
# drag and its error against Sangani & Acrivos at two resolutions; both give back the same analytic value.
ARRAYS = {0.4: 2.150, 0.6: 3.974, 0.8: 10.05, 0.9: 19.16}


def channel():
    out = []
    for N in (8, 16, 32):
        h = 1.0 / N
        lo, hi = 2.3 * h, 1.0 + 1.7 * h                     # 0.3 of a cell off the grid on both sides
        f = Flow((1, N + 4, 4), h, 1.0, (0, 0, 1.0))
        f.walls(1, lo, hi)
        f.run((hi - lo) ** 2 / np.pi ** 2, 1e-8, max_steps=20000)
        y = f.coords(2)[1].ravel()
        exact = np.where((y > lo) & (y < hi), 0.5 * (y - lo) * (hi - y), 0.0)
        out.append(dict(N=N, error=float(abs(f.velocity(2)[0, :, 0] - exact).max() / exact.max())))
    return out


def vortex():
    out, nu = [], 0.05
    for N in (16, 32, 64):
        h = 2.0 * np.pi / N
        f = Flow((1, N, N), h, nu, cg_tol=1e-6)
        _, y, z = f.coords(1)
        v = np.sin(y) * np.cos(z)
        _, y, z = f.coords(2)
        f.set_velocity(0.0, v, -np.cos(y) * np.sin(z))
        while f.t < 2.0 - 1e-9:
            f.step(min(0.2 * h * h, 2.0 - f.t))
        decay = np.exp(-2.0 * nu * f.t)
        out.append(dict(N=N, error=float(abs(f.velocity(1)[0] - decay * v[0]).max() / decay)))
    return out


def cavity():
    out = []
    for Re, column in ((100, 1), (1000, 2)):
        for N in (32, 64, 128):
            h = 1.0 / N
            f = Flow((1, N + 2, N + 2), h, 1.0 / Re)        # y along axis 1, the lid slides along z at y = 1
            f.walls(1, h, 1.0 + h, u_hi=(0, 0, 1.0))
            f.walls(2, h, 1.0 + h)
            steady = f.run(5.0, 1e-5, every=200)
            # w lies on the z faces: the plane z = 1/2 is face N/2 + 1
            u = f.velocity(2)[0, 1:-1, N // 2 + 1]
            y = (np.arange(N) + 0.5) * h
            at = np.interp(GHIA[:, 0], np.r_[0.0, y, 1.0], np.r_[0.0, u, 1.0])
            out.append(dict(Re=Re, N=N, steady=steady, error=float(abs(at - GHIA[:, column]).max()),
                            y=y.tolist(), u=u.tolist()))
    return out


def arrays(gpu):
    out = []
    for chi, ref in ARRAYS.items():
        for cells in (8, 16, 32):                           # cells per sphere diameter
            N = int(round(cells / chi))
            f = Flow((N, N, N), 1.0 / N, 1.0, (0, 0, 1.0), convection=False, gpu=gpu and N > 48)
            f.spheres([0.5, 0.5, 0.5], chi)
            steady = f.run(lambda s: s.mean_velocity()[2], 1e-4)
            K = float(1.0 / (3.0 * np.pi * chi * f.mean_velocity()[2]))
            out.append(dict(chi=chi, N=N, cells_per_d=N * chi, steady=steady, K=K, reference=ref, error=K / ref - 1.0))
    return out


def sphere(gpu):
    out = []
    # the narrow boxes only show what the grid does; the wide one is the comparison
    for Re, cells, width in ((100, 8, 8), (100, 12, 8), (100, 16, 8), (10, 12, 12), (20, 12, 12), (50, 12, 12), (100, 12, 12)):
        f = Flow((width * cells, width * cells, 20 * cells), 1.0 / cells, 1.0 / Re, gpu=gpu)
        f.spheres([width / 2 + 0.013, width / 2 + 0.017, 9.5], 1.0)
        f.sponge(lambda x, y, z: z < 1.5, 10.0, (0, 0, 1.0))
        f.set_velocity(0.0, 0.0, 1.0)
        steady = f.run(5.0, 3e-4, every=200, max_steps=20000)
        Cd = float(f.force_on_solids()[2] / (np.pi / 8.0))
        ref = standard_drag(Re)
        out.append(dict(Re=Re, cells_per_d=cells, width=width, steady=steady, Cd=Cd, reference=ref, error=Cd / ref - 1.0))
        print("   ", out[-1], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true")
    names = ("channel", "vortex", "cavity", "arrays", "sphere")
    ap.add_argument("--only", nargs="+", choices=names, default=names)
    a = ap.parse_args()
    path = os.path.join(ROOT, "results", "validation.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    res = {}
    if os.path.exists(path):
        with open(path) as f:
            res = json.load(f)
    for name in a.only:
        t = time.time()
        res[name] = globals()[name](*((a.gpu,) if name in ("arrays", "sphere") else ()))
        print(f"{name}  ({time.time() - t:.0f} s)")
        for r in res[name]:
            print("  ", {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items() if k not in ("y", "u")},
                  flush=True)
        with open(path, "w", newline="\n") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
