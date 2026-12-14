"""Many beds: porosity, pellet size spread, gas speed and random packing -> results/batch_<part>of<parts>.jsonl

    python scripts/batch.py --gpu                   # everything on one GPU
    python scripts/batch.py --gpu --part 2 --parts 4    # only every fourth bed, for four GPUs at the same time
    python scripts/batch.py --list                  # show the beds, compute nothing
    python scripts/batch.py --gpu --only 0 5        # only these beds -> results/batch_only.jsonl

128 beds whose porosity and size spread fill the plane evenly (Sobol points); every bed has its own random packing. Each is
solved at four gas speeds; all but the slowest also give the film coefficient (Sherwood number; in very slow gas H2O reaches
its limit within a pellet or two and the fit has nothing to hold on to). Eight of the beds are solved again on a finer grid.

One line per bed. Finished beds are skipped, so the script can be stopped and started again. Reynolds number, friction and
Sherwood number use the Sauter diameter, the one the Ergun equation asks for when the pellets differ in size.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.stats import qmc

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bedflow.bed_flow import solve_bed                              # noqa: E402
from bedflow.packing import random_packing                          # noqa: E402
from bedflow.transport import Vapour                                # noqa: E402

BEDS, CHECKS = 128, 8
POROSITY = (0.40, 0.50)                                             # below 0.38 spheres cannot be packed at random
SIZE_CV = (0.0, 0.20)                                               # standard deviation / mean of the pellet diameter
SPEEDS = (2.0, 10.0, 30.0, 60.0)                                    # target Reynolds numbers
L = 4.0                                                             # edge of the cube, from the sample-size study
CELLS, CELLS_FINE = 24, 32                                          # cells per pellet diameter
LAYERS = 2                                                          # copies along the flow for the film coefficient
SC = 1.08                                                           # H2O in H2 at 1173 K


def plan():
    """List of beds: id, porosity, size spread, seed, cells per diameter. The last eight repeat earlier beds."""
    x = qmc.scale(qmc.Sobol(2, seed=2026).random(BEDS), *zip(POROSITY, SIZE_CV))
    beds = [dict(id=i, porosity=round(float(p), 5), size_cv=round(float(s), 5), seed=1000 + i, cells_per_d=CELLS)
            for i, (p, s) in enumerate(x)]
    return beds + [dict(beds[i], id=BEDS + m, same_as=i, cells_per_d=CELLS_FINE)
                   for m, i in enumerate(range(0, BEDS, BEDS // CHECKS))]


def one(bed, gpu, max_steps):
    t0 = time.time()
    p = random_packing(bed["porosity"], L, size_cv=bed["size_cv"], seed=bed["seed"])
    d, eps = p.diameters, p.porosity
    d32 = float(np.sum(d ** 3) / np.sum(d ** 2))
    out = dict(bed, n=p.n, d_mean=float(d.mean()), d32=d32, cv_got=float(d.std() / d.mean()), runs=[])
    for Re in SPEEDS:
        r, f = solve_bed(p, Re, bed["cells_per_d"], gpu=gpu, max_steps=max_steps)
        run = dict(target=Re, Re=float(r["Re"] * d32), friction=float(r["friction"] * d32 ** 2), steady=bool(r["steady"]),
                   steps=int(r["steps"]), sideways=float(np.hypot(*r["u_side"]) / r["Re"]))
        if Re > 5.0:
            v = Vapour(f, p.centres, p.diameters, SC, LAYERS)
            run["vapour_steady"], run["Sh"] = bool(v.run()), v.sherwood_period()
            run["left"] = [float(f"{q:.5g}") for q in v.Y_eq - v.mixed()]      # driving force along the bed, every cell
        out["runs"].append(run)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="+")
    ap.add_argument("--max-steps", type=int, default=15000, help="give up waiting for a steady flow after this many")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if not 0 <= a.part < a.parts:
        ap.error("--part must be 0 ... parts - 1")
    beds = plan()
    if a.only is not None:
        beds, name = [beds[i] for i in a.only], "batch_only.jsonl"
    else:
        beds, name = beds[a.part::a.parts], f"batch_{a.part}of{a.parts}.jsonl"
    if a.list:
        for b in beds:
            print(b)
        return
    path = os.path.join(ROOT, "results", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            text = fh.read()
        good = [s for s in text.splitlines() if s.endswith("}")]    # a killed job can leave half a line
        if text != "".join(s + "\n" for s in good):
            with open(path, "w") as fh:
                fh.writelines(s + "\n" for s in good)
        done = {json.loads(s)["id"] for s in good}
    print(f"{name}: {len(beds)} beds, {len(done)} already done", flush=True)
    for b in beds:
        if b["id"] in done:
            continue
        r = one(b, a.gpu, a.max_steps)
        with open(path, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"bed {b['id']:3d}  porosity {b['porosity']:.3f}  spread {b['size_cv']:.3f}  Re "
              + " ".join(f"{q['Re']:.1f}" for q in r["runs"]) + "  friction "
              + " ".join(f"{q['friction']:.0f}" for q in r["runs"]) + "  Sh "
              + " ".join(f"{q['Sh']:.1f}" for q in r["runs"] if "Sh" in q)
              + f"  steady {all(q['steady'] and q.get('vapour_steady', True) for q in r['runs'])}  {r['seconds']:.0f} s",
              flush=True)
    print("all beds of this part are done", flush=True)


if __name__ == "__main__":
    main()
