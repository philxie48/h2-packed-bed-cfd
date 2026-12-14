import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bedflow import correlations as co                                     # noqa: E402
from bedflow.gas import FlowState, density, viscosity                      # noqa: E402
from bedflow.packing import _energy, bed, random_packing, slab_porosity    # noqa: E402


class Gas(unittest.TestCase):
    def test_room_temperature_values(self):
        self.assertAlmostEqual(viscosity(300.0) / 8.96e-6, 1.0, delta=0.02)        # handbook value
        self.assertAlmostEqual(density(273.15, 101325.0), 0.0899, delta=1e-4)

    def test_regime_is_continuum_at_pellet_scale(self):
        self.assertLess(FlowState().Kn, 1e-3)


class Correlations(unittest.TestCase):
    def test_ergun_viscous_limit_is_darcy(self):
        d, eps, mu, u = 0.012, 0.4, 2e-5, 1e-6
        self.assertAlmostEqual(co.ergun(u, d, eps, mu, 0.02) * co.kozeny_carman(d, eps, 150.0) / (mu * u),
                               1.0, places=5)

    def test_drag_tends_to_stokes(self):
        self.assertAlmostEqual(co.standard_drag(1e-4) * 1e-4 / 24.0, 1.0, delta=1e-3)


class Packings(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(1)
        x, d, L = rng.uniform(0, 3, (40, 3)).ravel(), rng.uniform(0.8, 1.2, 40), 3.0
        g = _energy(x, d, L)[1]
        for k in (0, 17, 64, 119):
            e = np.zeros_like(x)
            e[k] = 1e-6
            num = (_energy(x + e, d, L)[0] - _energy(x - e, d, L)[0]) / 2e-6
            self.assertAlmostEqual(num, g[k], places=6)

    def test_porosity_gap_and_seed(self):
        for eps, cv in ((0.40, 0.0), (0.42, 0.1), (0.48, 0.2)):
            p = random_packing(eps, L=4.0, size_cv=cv, gap=0.01, seed=3)
            self.assertAlmostEqual(p.porosity, eps, places=10)
            self.assertGreaterEqual(p.min_gap(), 0.01 * p.diameters.min())
        a, b = (random_packing(0.45, L=3.0, seed=s).centres for s in (5, 5))
        np.testing.assert_array_equal(a, b)

    def test_too_dense_is_refused(self):
        with self.assertRaises(ValueError):
            random_packing(0.34)

    def test_bed_keeps_the_porosity(self):
        """The middle of a two-layer bed must be the periodic packing itself."""
        p = random_packing(0.42, L=3.0, seed=2)
        c, d = bed(p, layers=2)
        # one full period around the middle, away from both open ends
        self.assertAlmostEqual(slab_porosity(c, d, p.L, 0.5 * p.L, 1.5 * p.L), 0.42, delta=0.003)


if __name__ == "__main__":
    unittest.main()
