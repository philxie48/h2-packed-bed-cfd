"""Write one OpenFOAM case.

    python scripts/make_case.py sphere cases/sphere_Re50 --re 50
    python scripts/make_case.py bed    cases/bed_s1     --porosity 0.42 --seed 1 --re 50

--re sets the gas velocity from the particle Reynolds number; --u gives it directly [m/s].
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bedflow.foam_case import bed_case, sphere_case         # noqa: E402
from bedflow.gas import FlowState                           # noqa: E402
from bedflow.packing import random_packing                  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("sphere", "bed"))
    ap.add_argument("case", help="folder to write")
    v = ap.add_mutually_exclusive_group()
    v.add_argument("--re", type=float, help="particle Reynolds number (default 10)")
    v.add_argument("--u", type=float, help="superficial velocity [m/s]")
    ap.add_argument("--T", type=float, default=1173.0, help="temperature [K]")
    ap.add_argument("--P", type=float, default=101325.0, help="pressure [Pa]")
    ap.add_argument("--d", type=float, default=0.012, help="mean pellet diameter [m]")
    ap.add_argument("--level", type=int, help="refinement on the pellets (default: sphere 5, bed 1)")
    b = ap.add_argument_group("bed")
    b.add_argument("--porosity", type=float, default=0.42)
    b.add_argument("--L", type=float, default=4.0, help="edge of the periodic packing, in pellet diameters")
    b.add_argument("--size-cv", type=float, default=0.0, help="sd / mean of the pellet diameter")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--cells-per-d", type=int, default=12)
    a = ap.parse_args()

    if os.path.exists(os.path.join(a.case, "case.json")):
        sys.exit(f"{a.case} already holds a case")
    one = FlowState(a.T, a.P, 1.0, a.d)
    st = FlowState(a.T, a.P, a.u if a.u else (a.re or 10.0) / one.Re, a.d)
    if a.kind == "sphere":
        sphere_case(a.case, st, **({} if a.level is None else dict(level=a.level)))
    else:
        p = random_packing(a.porosity, a.L, a.size_cv, seed=a.seed)
        bed_case(a.case, p, st, a.cells_per_d, **({} if a.level is None else dict(level=a.level)))
        print(f"{p.n} pellets per period, porosity {p.porosity:.4f}, smallest gap {p.min_gap():.4f} d")
    print(f"{a.case}: u = {st.u:.3g} m/s, Re = {st.Re:.3g}, Kn = {st.Kn:.1e}")


if __name__ == "__main__":
    main()
