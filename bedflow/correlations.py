"""Reference correlations the CFD is checked against."""
import math


def ergun(u, d, eps, mu, rho, A=150.0, B=1.75):
    """Pressure gradient of a packed bed [Pa/m] (Ergun 1952).

    u: superficial velocity, eps: bed porosity. A (viscous) and B (inertial) are the two constants
    that the Bayesian calibration will infer from the CFD runs.
    """
    viscous = A * mu * (1.0 - eps) ** 2 * u / (eps ** 3 * d ** 2)
    inertial = B * rho * (1.0 - eps) * u ** 2 / (eps ** 3 * d)
    return viscous + inertial


def kozeny_carman(d, eps, A=180.0):
    """Permeability of a sphere packing in the creeping-flow limit [m^2]."""
    return eps ** 3 * d ** 2 / (A * (1.0 - eps) ** 2)


def standard_drag(Re):
    """Drag coefficient of one sphere, 0.01 < Re < 260: the standard drag curve (Clift, Grace & Weber 1978)."""
    f = 0.1315 * Re ** (0.82 - 0.05 * math.log10(Re)) if Re <= 20.0 else 0.1935 * Re ** 0.6305
    return 24.0 / Re * (1.0 + f)


def sphere_drag(u, d, mu, rho):
    """Drag force on one isolated sphere [N]."""
    Re = rho * u * d / mu
    return standard_drag(Re) * 0.5 * rho * u ** 2 * math.pi * d ** 2 / 4.0


def sphere_sherwood(Re, Sc):
    """Film coefficient h d / D of one sphere, Re < 400 (Clift, Grace & Weber 1978)."""
    return 1.0 + (1.0 + Re * Sc) ** (1.0 / 3.0) * max(Re, 1.0) ** 0.077


def bed_sherwood_wakao(Re, Sc):
    """Packed bed, Re from 3 to 3000 on the superficial velocity (Wakao & Kagei 1982)."""
    return 2.0 + 1.1 * Sc ** (1.0 / 3.0) * Re ** 0.6


def bed_sherwood_gnielinski(Re, Sc, eps):
    """Packed bed of spheres, Re < 1000 on the superficial velocity (Gnielinski; heat transfer, used by analogy)."""
    R = Re / eps
    lam = 0.664 * math.sqrt(R) * Sc ** (1.0 / 3.0)
    turb = 0.037 * R ** 0.8 * Sc / (1.0 + 2.443 * R ** -0.1 * (Sc ** (2.0 / 3.0) - 1.0))
    return (1.0 + 1.5 * (1.0 - eps)) * (2.0 + math.hypot(lam, turb))
