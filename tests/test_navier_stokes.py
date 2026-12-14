import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bedflow.bed_flow import make_flow, solve_bed          # noqa: E402
from bedflow.navier_stokes import Flow                     # noqa: E402
from bedflow.packing import random_packing                 # noqa: E402

try:
    import bedflow.kernels_gpu                             # noqa: F401
    GPU = True
except Exception:                                          # no CuPy, or no usable GPU
    GPU = False


class Solver(unittest.TestCase):
    def test_channel_is_second_order(self):
        err = []
        for N in (8, 16):
            h = 1.0 / N
            lo, hi = 2.3 * h, 1.0 + 1.7 * h
            f = Flow((1, N + 4, 4), h, 1.0, (0, 0, 1.0))
            f.walls(1, lo, hi)
            f.run(0.1, 1e-8, max_steps=5000)
            y = f.coords(2)[1].ravel()
            exact = np.where((y > lo) & (y < hi), 0.5 * (y - lo) * (hi - y), 0.0)
            err.append(abs(f.velocity(2)[0, :, 0] - exact).max() / exact.max())
        self.assertLess(err[1], 0.004)
        self.assertGreater(err[0] / err[1], 3.5)

    def test_vortex_keeps_its_shape(self):
        N, nu = 32, 0.05
        h = 2.0 * np.pi / N
        f = Flow((1, N, N), h, nu, cg_tol=1e-6)
        _, y, z = f.coords(1)
        v = np.sin(y) * np.cos(z)
        _, y, z = f.coords(2)
        f.set_velocity(0.0, v, -np.cos(y) * np.sin(z))
        for _ in range(100):
            f.step(0.2 * h * h)
        self.assertLess(abs(f.velocity(1)[0] - np.exp(-2.0 * nu * f.t) * v[0]).max(), 1e-3)

    def test_array_drag(self):
        """Simple cubic array, diameter 0.8 of the spacing: drag 10.05 (Sangani & Acrivos)."""
        N = 30
        f = Flow((N, N, N), 1.0 / N, 1.0, (0, 0, 1.0), convection=False)
        f.spheres([0.5, 0.5, 0.5], 0.8)
        self.assertTrue(f.run(lambda s: s.mean_velocity()[2], 1e-4))
        self.assertAlmostEqual(1.0 / (3.0 * np.pi * 0.8 * f.mean_velocity()[2]) / 10.05, 1.0, delta=0.02)

    def test_steady_state_ignores_the_time_step(self):
        u = []
        for dt in (2e-4, 8e-5):
            f = make_flow(random_packing(0.5, L=2.0, seed=4), 20.0, 12)
            f.run(0.02, 1e-6, dt=dt)
            u.append(f.mean_velocity())
        np.testing.assert_allclose(u[0], u[1], atol=1e-5 * u[0][2])

    def test_flow_is_divergence_free_and_outside_the_pellets(self):
        r, f = solve_bed(random_packing(0.5, L=2.0, seed=4), 20.0, 12)
        self.assertTrue(r["steady"])
        u, v, w = (f.velocity(a) for a in range(3))
        div = sum(np.roll(q, -1, a) - q for a, q in enumerate((u, v, w)))
        self.assertLess(abs(div).max(), 1e-3 * r["Re"])
        for a in range(3):
            self.assertEqual(abs(f.velocity(a)[f.owner[a] >= 0]).max(), 0.0)
        # the same flow crosses every section of the bed
        self.assertLess(np.ptp(w.mean(axis=(0, 1))) / w.mean(), 1e-3)

    @unittest.skipUnless(GPU, "needs CuPy and an NVIDIA GPU")
    def test_gpu_agrees_with_cpu(self):
        p = random_packing(0.45, L=2.0, seed=1)
        a, b = (make_flow(p, 50.0, 12, gpu) for gpu in (False, True))
        for _ in range(40):
            a.step()
            b.step()
        for c in range(3):
            np.testing.assert_allclose(a.velocity(c), b.velocity(c), atol=1e-10 * a.umax)


if __name__ == "__main__":
    unittest.main()
