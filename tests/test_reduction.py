import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bedflow.bed_flow import solve_bed                     # noqa: E402
from bedflow.correlations import sphere_sherwood           # noqa: E402
from bedflow.navier_stokes import Flow                     # noqa: E402
from bedflow.packing import random_packing                 # noqa: E402
from bedflow.pellet import Pellets, reduce_bed             # noqa: E402
from bedflow.transport import Vapour                       # noqa: E402

try:
    import bedflow.kernels_gpu                             # noqa: F401
    GPU = True
except Exception:                                          # no CuPy, or no usable GPU
    GPU = False


class Reduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = random_packing(0.45, L=2.0, seed=4)
        cls.flow = solve_bed(cls.p, 10.0, 12)[1]

    def vapour(self, flow=None, **kw):
        return Vapour(flow or self.flow, self.p.centres, self.p.diameters, 1.08, **kw)

    def test_released_water_leaves_with_the_gas(self):
        v = self.vapour(layers=2)
        self.assertTrue(v.run())
        self.assertAlmostEqual(v.outflow() / v.release().sum(), 1.0, delta=1e-4)
        self.assertLess(np.nanmax(v.field()), 1.001)

    def test_slow_reaction_counts_the_true_surface(self):
        v = self.vapour()
        k = 1e-4
        v.set_rate(k)
        v.run(1e-4)
        self.assertAlmostEqual(v.release().sum() / (k * np.pi * np.sum(self.p.diameters ** 2)), 1.0, delta=0.01)

    def test_one_sphere(self):
        Re, c, w = 20.0, 8, 6
        f = Flow((w * c, w * c, 10 * c), 1.0 / c, 1.0 / Re)
        at = [[w / 2 + 0.013, w / 2 + 0.017, 4.5]]
        f.spheres(at, 1.0)
        f.sponge(lambda x, y, z: z < 1.5, 10.0, (0, 0, 1.0))
        f.set_velocity(0.0, 0.0, 1.0)
        f.run(5.0, 1e-2, every=100, max_steps=5000)
        v = Vapour(f, at, [1.0], 1.0)
        v.run(1e-3)
        self.assertAlmostEqual(v.release().sum() / (np.pi * v.D) / sphere_sherwood(Re, 1.0), 1.0, delta=0.05)

    def test_film_coefficient_does_not_care_where_the_gas_enters(self):
        moved = random_packing(0.45, L=2.0, seed=4)
        moved.centres = (moved.centres + [0.0, 0.0, 1.0]) % 2.0
        Sh = []
        for p, f in ((self.p, self.flow), (moved, solve_bed(moved, 10.0, 12)[1])):
            v = Vapour(f, p.centres, p.diameters, 1.08, layers=2)
            v.run()
            Sh.append(v.sherwood_period())
        self.assertAlmostEqual(Sh[0] / Sh[1], 1.0, delta=0.08)

    def test_lone_pellet_formula(self):
        """The exact reduction time against stepping dX/dt with k_eff and a film in series."""
        q, Sh = Pellets(), 8.0
        X = np.linspace(0.0, 0.95, 20001)
        mid = 0.5 * (X[1:] + X[:-1])
        k = 1.0 / (1.0 / q.k_eff(mid) + q.Sc / Sh)
        t = np.sum(np.diff(X) * q.N / (6.0 * k * q.Y_eq)) * q.second
        self.assertAlmostEqual(t / float(q.lone_pellet(0.95, Sh)), 1.0, delta=1e-4)

    def test_oxygen_balance(self):
        q = Pellets()
        v = self.vapour(Y_eq=q.Y_eq)
        out = reduce_bed(v, q, dX=0.15, X_end=0.9)
        t = np.array([s["t"] for s in out]) / q.second
        left = np.trapezoid([s["Y_out"] for s in out], t) * self.flow.mean_velocity()[2] * self.p.L ** 2
        removed = q.N * np.pi / 6.0 * np.sum(self.p.diameters ** 3) * out[-1]["mean"]
        self.assertAlmostEqual(left / removed, 1.0, delta=0.02)

    @unittest.skipUnless(GPU, "needs CuPy and an NVIDIA GPU")
    def test_gpu_agrees_with_cpu(self):
        g = solve_bed(self.p, 10.0, 12, gpu=True)[1]
        a, b = self.vapour(layers=2), self.vapour(g, layers=2)
        a.step(200)
        b.step(200)
        np.testing.assert_allclose(a.field(), b.field(), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
