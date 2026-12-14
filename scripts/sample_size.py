"""How large must the sample be, and how much do two random packings differ? -> results/sample_size.jsonl

    python scripts/sample_size.py --gpu

Every packing is solved at a slow and a faster gas speed. Friction = A + B Re / (1 - porosity), so the two runs give the
two Ergun constants of that packing. The faster run also gives the film coefficient (Sherwood number).

One line per packing. Finished packings are skipped, so the script can be stopped and started again. The sizes take
turns, so a partial result already covers all of them.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bedflow.bed_flow import solve_bed                              # noqa: E402
from bedflow.packing import random_packing                          # noqa: E402
from bedflow.transport import Vapour                                # noqa: E402

PACKINGS = {2: 24, 3: 16, 4: 10, 5: 6, 6: 4}                        # edge of the cube in diameters: number of packings
LAYERS = {2: 3, 3: 2, 4: 2, 5: 1, 6: 1}                             # copies along the flow for the film coefficient
SC = 1.08                                                           # H2O in H2 at 1173 K


def one(L, seed, a):
    t0 = time.time()
    p = random_packing(a.porosity, float(L), seed=seed)
    d, eps = float(p.diameters.mean()), p.porosity                  # a whole number of pellets: d is not exactly 1
    out = dict(L=L, seed=seed, n=p.n, d=d, porosity=eps, cells_per_d=a.cells_per_d)
    x, fr = [], []
    for name, Re in (("slow", a.slow), ("fast", a.fast)):
        r, f = solve_bed(p, Re, a.cells_per_d, gpu=a.gpu)
        x.append(r["Re"] * d / (1.0 - eps))
        fr.append(r["friction"] * d ** 2)
        out[name] = dict(Re=float(r["Re"] * d), friction=float(fr[-1]), steady=bool(r["steady"]), steps=int(r["steps"]),
                         sideways=float(np.hypot(*r["u_side"]) / r["Re"]))
    out["B"] = float((fr[1] - fr[0]) / (x[1] - x[0]))
    out["A"] = float(fr[0] - out["B"] * x[0])
    v = Vapour(f, p.centres, p.diameters, SC, LAYERS[L])
    out["vapour_steady"], out["Sh"] = bool(v.run()), v.sherwood()
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--porosity", type=float, default=0.42)
    ap.add_argument("--slow", type=float, default=2.0, help="target Reynolds number of the slow run")
    ap.add_argument("--fast", type=float, default=40.0)
    ap.add_argument("--cells-per-d", type=int, default=24)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    path = os.path.join(ROOT, "results", "sample_size.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            done = {(r["L"], r["seed"]) for r in map(json.loads, fh)}
    rounds = max(PACKINGS.values())
    # spread the few large packings over the many small ones
    jobs = sorted(((s + 0.5) / m * rounds, L, s) for L, m in PACKINGS.items() for s in range(m))
    for _, L, s in jobs:
        if (L, s) in done:
            continue
        r = one(L, s, a)
        with open(path, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"L {L} seed {s:2d}  A {r['A']:.1f}  B {r['B']:.3f}  Sh {r['Sh']:.2f}  Re {r['slow']['Re']:.2f} "
              f"{r['fast']['Re']:.1f}  steady {r['slow']['steady']} {r['fast']['steady']} {r['vapour_steady']}  "
              f"{r['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
