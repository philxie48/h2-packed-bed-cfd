"""Hydrogen properties (ideal gas, Sutherland viscosity) and the numbers that decide the flow regime."""
import math
from dataclasses import dataclass

R_GAS = 8.314462618        # J/(mol K)
M_H2 = 2.01588e-3          # kg/mol
# Sutherland's law for H2 (White, Viscous Fluid Flow)
MU_REF, T_REF, S_H2 = 8.411e-6, 273.0, 97.0


def viscosity(T):
    """Dynamic viscosity of H2 [Pa s]; T in K."""
    return MU_REF * (T / T_REF) ** 1.5 * (T_REF + S_H2) / (T + S_H2)


def density(T, P):
    """Ideal-gas density of H2 [kg/m^3]; T in K, P in Pa."""
    return P * M_H2 / (R_GAS * T)


def mean_free_path(T, P):
    """Mean free path of H2 [m], from its viscosity."""
    return viscosity(T) / P * math.sqrt(math.pi * R_GAS * T / (2.0 * M_H2))


@dataclass(frozen=True)
class FlowState:
    """One operating point of the bed."""
    T: float = 1173.0        # K
    P: float = 101325.0      # Pa
    u: float = 1.0           # superficial velocity, m/s
    d: float = 0.012         # pellet diameter, m

    @property
    def mu(self):
        return viscosity(self.T)

    @property
    def rho(self):
        return density(self.T, self.P)

    @property
    def nu(self):
        return self.mu / self.rho

    @property
    def Re(self):
        """Particle Reynolds number, superficial velocity and pellet diameter."""
        return self.u * self.d / self.nu

    @property
    def Kn(self):
        """Knudsen number on the pellet diameter; the no-slip continuum equations need Kn << 0.01."""
        return mean_free_path(self.T, self.P) / self.d
