"""Reduction of iron oxide pellets by hydrogen: the shrinking-core model, coupled to the gas in the bed.

A pellet is an oxide core under a porous iron layer. Hydrogen passes the gas film (solved by the CFD, not assumed),
diffuses through the iron layer and reacts at the core. Per outer surface the last two add up to one rate constant

    1 / k_eff = (R / r)^2 / k + R (R - r) / (D_e r) ,    r = R (1 - X)^(1/3)

with X the share of oxygen removed. The bed sees the pellets only through k_eff, one value per pellet.

One overall step Fe2O3 + 3 H2 -> 2 Fe + 3 H2O with the equilibrium of the slowest one, FeO + H2 = Fe + H2O, at constant
temperature. The gas in a bed is replaced thousands of times while a pellet reacts, so the gas is always steady.

Where the numbers come from
  Y_EQ    Baur-Glaessner diagram: 62 % H2 in equilibrium with Fe and FeO at 1173 K, 65 % at 1123 K
  E_A     75 kJ/mol for reduction with H2, Ali et al. (2022), steel research int., doi 10.1002/srin.202200043
  K_1123, DE_D
          chosen by hand so that a lone 11 mm pellet follows the curve measured in pure H2 at 1123 K (porosity 26 %,
          Kazemi et al., shown in Fig. 2a of the same paper): about half reduced after 3 min and 95 % after 11 min.
          One curve cannot separate the two, so they are plausible values, not measured constants.
"""
import math

import numpy as np

from .gas import R_GAS, viscosity, density

Y_EQ = {1123.0: 0.35, 1173.0: 0.38}
E_A = 75.0e3                # J/mol
K_1123 = 0.35               # m/s
DE_D = 0.20                 # effective over free diffusion coefficient in the iron layer
RHO_OXIDE, M_OXIDE = 5240.0, 0.15969        # Fe2O3: kg/m^3, kg/mol


def diffusivity(T, P):
    """H2-H2O diffusion coefficient [m^2/s], Fuller, Schettler & Giddings."""
    return 1.0e-7 * T ** 1.75 * math.sqrt(1 / 2.016 + 1 / 18.015) / (P / 101325.0 * (7.07 ** (1 / 3) + 12.7 ** (1 / 3)) ** 2)


class Pellets:
    """Material data of one operating point, in the units of the solver (pellet diameter d = 1, nu = 1)."""

    def __init__(self, T=1173.0, P=101325.0, d=0.012, pellet_porosity=0.26):
        self.T, self.P, self.d = T, P, d
        self.nu = viscosity(T) / density(T, P)
        D = diffusivity(T, P)
        self.Sc = self.nu / D
        self.Y_eq = float(np.interp(T, sorted(Y_EQ), [Y_EQ[t] for t in sorted(Y_EQ)]))
        self.k = K_1123 * math.exp(E_A / R_GAS * (1 / 1123.0 - 1 / T)) * d / self.nu
        self.De = DE_D / self.Sc
        # oxygen to remove per pellet volume over moles of gas per volume
        self.N = 3.0 * RHO_OXIDE * (1.0 - pellet_porosity) / M_OXIDE / (P / (R_GAS * T))
        self.second = d ** 2 / self.nu              # solver time -> s

    def k_eff(self, X, diameter=1.0):
        """Rate constant per outer surface; zero once a pellet is finished."""
        X, R = np.asarray(X, float), np.asarray(diameter, float) / 2.0
        r = R * np.cbrt(np.clip(1.0 - X, 1e-9, 1.0))
        return np.where(X < 0.999, 1.0 / ((R / r) ** 2 / self.k + R * (R - r) / (self.De * r)), 0.0)

    def lone_pellet(self, X, Sh, Y=0.0, diameter=1.0):
        """Time [s] for one pellet in gas of constant composition Y to reach X (exact solution)."""
        X, R = np.asarray(X, float), diameter / 2.0
        c = np.cbrt(1.0 - X)
        film = X * diameter * self.Sc / (3.0 * Sh)
        layer = R * (1.0 - 3.0 * c ** 2 + 2.0 * c ** 3) / (6.0 * self.De)
        return self.N * R * (film + layer + (1.0 - c) / self.k) / (self.Y_eq - Y) * self.second


def reduce_bed(vapour, pellets, dX=0.08, X_end=0.95, log=None):
    """Follow the reduction of every pellet of a Vapour domain until the bed has reached X_end.

    Midpoint steps, limited so that no pellet gains more than dX in one. Returns a list of records: time [s], X per
    pellet, and the gas field at that moment.
    """
    v, vol = vapour, np.pi / 6.0 * vapour.diameter ** 3
    full = np.pi * v.diameter ** 2
    weight = vol * v.area / full                                # pellets cut by the inlet or outlet count in part

    def rate(X):
        v.set_rate(pellets.k_eff(X, v.diameter))
        v.run(1e-3)
        return np.where(v.area > 0, v.release() / np.maximum(v.area, 1e-12), 0.0) * full / (pellets.N * vol)

    X, t, out = np.zeros(len(vol)), 0.0, []
    while True:
        r = rate(X)
        mean = float((X * weight).sum() / weight.sum())
        out.append(dict(t=t * pellets.second, X=X.copy(), mean=mean, Y=v.field(), Y_out=float(v.mixed()[-1])))
        if log:
            log(out[-1])
        if mean >= X_end:
            return out
        dt = dX / r.max()
        X = np.minimum(X + dt * rate(np.minimum(X + 0.5 * dt * r, 1.0)), 1.0)
        t += dt
