"""Flow through a periodic packing with the in-house solver.

The packing fills a fully periodic cube, so there is no inlet, no outlet and no side wall: the box is a piece from
the middle of a large bed. A mean pressure gradient drives the gas along z and the superficial velocity is
the result. Units: mean pellet diameter = 1, nu = 1, rho = 1. The superficial velocity is then the particle Reynolds
number, and only the porosity and the Reynolds number matter, not the gas.
"""
from .correlations import ergun
from .navier_stokes import Flow


def friction(G, Re, eps):
    """Pressure gradient without its known scaling: the Ergun equation reads friction = A + B Re / (1 - eps)."""
    return G * eps ** 3 / ((1.0 - eps) ** 2 * Re)


def make_flow(packing, Re, cells_per_d, gpu=False, shift=(0.0, 0.0, 0.0)):
    """Solver for a packing, driven by the pressure gradient the Ergun equation predicts for `Re`.

    shift moves the pellets against the grid; the answer should not care.
    """
    n = int(round(packing.L * cells_per_d))
    f = Flow((n, n, n), packing.L / n, 1.0, (0.0, 0.0, ergun(Re, 1.0, packing.porosity, 1.0, 1.0)), gpu=gpu)
    f.spheres(packing.centres + shift, packing.diameters)
    return f


def solve_bed(packing, Re, cells_per_d=24, gpu=False, tol=1e-4, max_steps=40000, shift=(0.0, 0.0, 0.0)):
    """Run to the steady state; returns the results and the solver."""
    f = make_flow(packing, Re, cells_per_d, gpu, shift)
    G, eps = f.g[2], packing.porosity
    # the mean flow settles within U / (eps G), the time in which the drag takes up the driving force
    steady = f.run(lambda s: abs(s.mean_velocity()[2]) / (eps * G), tol, max_steps=max_steps)
    u = f.mean_velocity()
    return dict(porosity=eps, L=packing.L, seed=packing.info.get("seed"), cells_per_d=f.n[0] / packing.L, G=G,
                Re=u[2], u_side=[u[0], u[1]], friction=friction(G, u[2], eps), steady=steady, steps=f.steps), f
