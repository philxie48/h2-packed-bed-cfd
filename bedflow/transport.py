"""Water vapour carried by the gas through a bed whose pellets release it.

    dY/dt + div(u Y) = D lap(Y)                       in the gas
    release = k (Y_eq - Y)   per pellet surface       on the pellets (k = inf: the gas at the surface is at Y_eq)

Y is the mole fraction of H2O in H2. One H2 is used for every H2O that forms, so the reaction does not add gas. The flow
is the one solved for pure H2: the change of density and viscosity with Y is left out.

The flow is periodic, the gas composition is not: fresh gas enters at z = 0 and passes `layers` copies of the packing,
getting wetter on the way. The sides stay periodic.

Discretisation: same grid as the flow. Convection with the van Leer limiter, through the open faces, so it conserves
H2O exactly. Diffusion between cells whose centres lie in the gas; next to a pellet it uses the exact distance to the
surface. The reaction counts the true pellet surface, not the staircase.
"""
import numpy as np


def links(flow, centres, diameters, layers):
    """Every line from a gas cell centre to a neighbour centre inside a pellet.

    Returns the mask of gas cells (one period) and, per link: cell index in the stacked domain, wall distance / h,
    |n| (share of the surface normal along the link), pellet index, and which copy of the pellet along z.
    """
    n, h = np.array(flow.n), flow.h
    c, r = np.asarray(centres, float) / h - 0.5, np.asarray(diameters, float) / 2.0 / h
    owner = np.full(flow.n, -1, np.int64)
    for m in range(len(r)):
        ax = [np.arange(int(np.ceil(q - r[m])), int(np.floor(q + r[m])) + 1) for q in c[m]]
        inside = sum(((a - q) ** 2).reshape([-1 if b == k else 1 for k in range(3)])
                     for b, (a, q) in enumerate(zip(ax, c[m]))) < r[m] ** 2
        i = np.ix_(*(a % q for a, q in zip(ax, n)))
        owner[i] = np.where(inside, m, owner[i])
    gas = owner < 0
    out = []
    for b in range(3):
        for sg in (-1, 1):
            nb = np.roll(owner, -sg, b)
            cell = np.argwhere(gas & (nb >= 0))
            m = nb[tuple(cell.T)]
            rel = cell - c[m]
            rel -= n * np.round(rel / n)
            off2 = (rel ** 2).sum(1) - rel[:, b] ** 2
            half = np.sqrt(np.maximum(r[m] ** 2 - off2, 0.0))
            theta = np.clip(-sg * rel[:, b] - half, 1e-3, 1.0)
            copy = np.round((cell[:, 2] - rel[:, 2] - c[m, 2]) / n[2]).astype(int)
            for layer in range(layers):
                z = cell[:, 2] + layer * n[2]
                ok = np.ones(len(z), bool) if b < 2 else (z + sg >= 0) & (z + sg < layers * n[2])
                idx = (cell[:, 0] * n[1] + cell[:, 1]) * layers * n[2] + z
                out.append((idx[ok], theta[ok], (half / r[m])[ok], m[ok], (copy + layer)[ok]))
    return gas, [np.concatenate(q) for q in zip(*out)]


class Vapour:
    """H2O in the gas of a solved Flow. Units as in bed_flow: pellet diameter 1, nu 1."""

    def __init__(self, flow, centres, diameters, Sc, layers=1, Y_in=0.0, Y_eq=1.0):
        self.f, self.k, self.layers = flow, flow.k, layers
        self.h, self.D, self.Y_in, self.Y_eq = flow.h, flow.nu / Sc, Y_in, Y_eq
        self.L = flow.n[2] * flow.h
        self.n = (flow.n[0], flow.n[1], layers * flow.n[2])
        xp = self.k.xp
        self.d = np.asarray(diameters, float)
        gas, (cell, theta, normal, pellet, copy) = links(flow, centres, diameters, layers)
        self.gas = np.tile(gas, (1, 1, layers))
        # every copy of a pellet along the bed counts as its own pellet
        self.ids, self.pellet = np.unique(pellet + len(self.d) * (copy + 1), return_inverse=True)
        self.diameter = self.d[self.ids % len(self.d)]
        self.z = np.asarray(centres, float)[self.ids % len(self.d), 2] + (self.ids // len(self.d) - 1) * self.L
        self.cell, self.theta = cell, theta
        # lines through gaps narrower than a cell are missing, so scale each pellet to its true surface
        one = np.bincount(pellet, normal, minlength=len(self.d)) * self.h ** 2 / layers
        self.normal = normal * (np.pi * self.d ** 2 / one)[pellet]
        self.area = np.bincount(self.pellet, self.normal) * self.h ** 2     # surface inside the domain
        self.whole = (self.z - self.diameter / 2 > 0) & (self.z + self.diameter / 2 < layers * self.L)
        self.u = xp.asarray(np.stack([flow.velocity(a) for a in range(3)]).reshape(3, -1))
        self.speed = float(abs(self.u).sum(0).max())
        self.mask = xp.asarray(gas.ravel().astype(float))
        self.Y = xp.full(int(np.prod(self.n)), float(Y_in))
        self.Yo = self.Y.copy()
        self.set_rate(np.inf)

    def set_rate(self, k):
        """Surface rate constant, one number or one per pellet."""
        k = np.broadcast_to(np.asarray(k, float), self.ids.shape)[self.pellet]
        with np.errstate(divide="ignore"):
            # film inside the cell and reaction in series
            self.g = 1.0 / (self.theta * self.h / self.D + 1.0 / (k * self.normal)) / self.h
        self.G = self.k.xp.asarray(np.bincount(self.cell, self.g, minlength=self.gas.size))

    def step(self, m=1, safety=0.9):
        # convection and diffusion share one limit: each alone within its own is not enough
        dt = safety / (6.0 * self.D / self.h ** 2 + 2.0 * self.speed / self.h)
        self.k.use_threads(self.Y.size, self.f.threads)
        for _ in range(m):
            self.k.carry(self.Y, self.Yo, self.u, self.mask, self.G, self.Y_in, self.Y_eq, self.D, self.h, dt, *self.f.n,
                         self.layers)
            self.Y, self.Yo = self.Yo, self.Y
        return m * dt

    def run(self, tol=1e-4, every=200, max_steps=400000):
        """Step until steady; returns True if it was reached.

        Two tests: what the pellets release leaves with the gas, and the driving force left at the outlet,
        Y_eq - Y, has stopped changing. The second one matters in long beds, where the gas is almost at Y_eq and
        the balance no longer sees the far end. Both are within tol (the second per time the gas needs to pass).
        """
        steps, pore = 0, self.gas.mean()
        passing = self.layers * self.L * pore / abs(self.f.mean_velocity()[2])
        left = self.Y_eq - self.mixed()[-1]
        while steps < max_steps:
            dt = self.step(every)
            steps += every
            made, old = self.release().sum(), left
            left = self.Y_eq - self.mixed()[-1]
            if abs(self.outflow() - made) <= tol * abs(made) and abs(left - old) * passing / dt <= 10 * tol * abs(left):
                return True
        return False

    # ---- results
    def field(self):
        """Y in the gas cells, nan in the pellets."""
        return np.where(self.gas, self.k.to_numpy(self.Y).reshape(self.n), np.nan)

    def release(self):
        """H2O released by each pellet inside the domain, as (mole fraction) x (volume flow)."""
        y = self.k.to_numpy(self.Y)[self.cell]
        return np.bincount(self.pellet, self.g * (self.Y_eq - y)) * self.h ** 3

    def outflow(self):
        """H2O that leaves at the end minus H2O that enters."""
        w = self.f.velocity(2)[:, :, 0]
        y = self.k.to_numpy(self.Y).reshape(self.n)
        into = np.where(w > 0, self.Y_in, y[:, :, 0])
        return float((w * (y[:, :, -1] - into)).sum()) * self.h ** 2

    def mixed(self):
        """Flow-weighted mean Y on the cross-sections between cells, at z = h, 2h, ..."""
        w = np.tile(self.f.velocity(2), (1, 1, self.layers))[:, :, 1:]
        y = self.k.to_numpy(self.Y).reshape(self.n)
        return (w * np.where(w > 0, y[:, :, :-1], y[:, :, 1:])).sum((0, 1)) / w.sum((0, 1))

    def sherwood(self):
        """Film coefficient of the bed, h d / D (needs k = inf).

        Y_eq - Y falls exponentially along the bed, with slope h a / u. The slope is fitted from one diameter behind
        the inlet to the point where 1/10000 of the driving force is left; beyond it only round-off-like leaks remain.
        """
        left = (self.Y_eq - self.mixed()) / (self.Y_eq - self.Y_in)
        z = (np.arange(len(left)) + 1) * self.h
        end = np.argmax(left < 1e-4) if (left < 1e-4).any() else len(left)
        use = (z > 1.0) & (np.arange(len(left)) < end)
        return self._film(-np.polyfit(z[use], np.log(left[use]), 1)[0])

    def sherwood_period(self):
        """Film coefficient from the decay over exactly one period of the packing (needs k = inf and two layers).

        In slow gas the fit of sherwood() sees only two or three diameters of the bed, and the answer depends on which
        ones. Behind the inlet the decay repeats with the packing, so over a full period the place does not matter.
        """
        if self.layers < 2:
            raise ValueError("needs at least two layers")
        left, n = self.Y_eq - self.mixed(), self.f.n[2]
        a = np.arange(n // 2, n - 1)                                # planes in the second half of the first copy
        return self._film(float(np.mean(np.log(left[a] / left[a + n]))) / self.L)

    def _film(self, slope):
        a = np.pi * np.sum(self.d ** 2) / (self.f.n[0] * self.f.n[1] * self.f.n[2] * self.h ** 3)
        d = np.sum(self.d ** 3) / np.sum(self.d ** 2)
        return float(slope * self.f.mean_velocity()[2] / a * d / self.D)
