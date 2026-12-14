"""Random packings of spherical pellets in a periodic cube.

Method: draw the diameters, scale them so the cube has exactly the requested porosity, drop the centres at
random, then push overlapping pellets apart by minimising a soft-sphere overlap energy (L-BFGS).

Touching spheres make a mesh of infinitely thin wedges, so the overlap test uses diameters inflated by
`gap`: the finished pellets are always at least gap * (mean diameter of the pair) apart, and the porosity
of the packing that gets meshed is still exactly the requested one.

Lengths are in mean pellet diameters.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

# Random close packing of equal spheres fills about 64 % of space; denser targets cannot be reached.
PHI_RCP = 0.64


@dataclass
class Packing:
    centres: np.ndarray                     # (n, 3), inside [0, L)^3
    diameters: np.ndarray                   # (n,)
    L: float                                # edge of the periodic cube
    info: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.diameters)

    @property
    def porosity(self):
        return 1.0 - np.pi / 6.0 * np.sum(self.diameters ** 3) / self.L ** 3

    def min_gap(self):
        """Smallest surface-to-surface distance between two pellets (negative = overlap)."""
        i, j, _, dist = _pairs(self.centres, self.L, 2.0 * self.diameters.max())
        return float(np.min(dist - 0.5 * (self.diameters[i] + self.diameters[j])))

    def save(self, path):
        np.savez(path, centres=self.centres, diameters=self.diameters, L=self.L,
                 seed=self.info.get("seed", -1))

    @classmethod
    def load(cls, path):
        with np.load(path) as m:
            return cls(m["centres"], m["diameters"], float(m["L"]), dict(seed=int(m["seed"])))


def _pairs(x, L, r_max):
    """Periodic neighbour pairs closer than r_max: indices i < j, vectors x_i - x_j, distances."""
    x = np.mod(x, L)
    x[x >= L] = 0.0                         # np.mod can return L itself for tiny negative numbers
    ij = cKDTree(x, boxsize=L).query_pairs(r_max, output_type="ndarray")
    i, j = ij[:, 0], ij[:, 1]
    r = x[i] - x[j]
    r -= L * np.round(r / L)
    return i, j, r, np.linalg.norm(r, axis=1)


def _energy(flat, d, L):
    """Sum of 0.5 * overlap^2 over all pairs, and its gradient."""
    x = flat.reshape(-1, 3)
    i, j, r, dist = _pairs(x, L, d.max())
    sij = 0.5 * (d[i] + d[j])
    hit = dist < sij
    i, j, r, dist, ov = i[hit], j[hit], r[hit], np.maximum(dist[hit], 1e-12), (sij - dist)[hit]
    f = -(ov / dist)[:, None] * r           # dE/dx_i
    g = np.zeros_like(x)
    np.add.at(g, i, f)
    np.add.at(g, j, -f)
    return 0.5 * float(np.sum(ov ** 2)), g.ravel()


def random_packing(porosity=0.42, L=4.0, size_cv=0.0, gap=0.01, seed=0, max_tries=10):
    """Pack pellets to exactly `porosity` in a periodic cube of edge L (in mean pellet diameters).

    size_cv: standard deviation / mean of the pellet diameter (normal, cut at 3 sd).
    Raises ValueError if the target is denser than random close packing, RuntimeError if no
    overlap-free packing was found.
    """
    if not 0.0 < porosity < 1.0:
        raise ValueError("porosity must be between 0 and 1")
    if not 0.0 <= size_cv < 0.33:
        raise ValueError("size_cv must be in [0, 0.33)")
    phi = (1.0 - porosity) * (1.0 + gap) ** 3
    if phi > PHI_RCP:
        raise ValueError(f"porosity {porosity:g} with a {gap:.1%} gap needs a packed fraction of {phi:.3f}, "
                         f"above random close packing ({PHI_RCP}); raise the porosity or shrink the gap")
    rng = np.random.default_rng(seed)
    n = max(2, int(round((1.0 - porosity) * L ** 3 / (np.pi / 6.0 * (1.0 + 3.0 * size_cv ** 2)))))
    for attempt in range(1, max_tries + 1):
        d = 1.0 + size_cv * np.clip(rng.standard_normal(n), -3.0, 3.0)
        d *= ((1.0 - porosity) * L ** 3 / (np.pi / 6.0 * np.sum(d ** 3))) ** (1.0 / 3.0)
        x0 = rng.uniform(0.0, L, (n, 3)).ravel()
        # aim for half as much gap again, so the finite tolerance of the minimiser cannot eat into `gap`
        for aim in (1.5 * gap, 1.1 * gap):
            res = minimize(_energy, x0, args=(d * (1.0 + aim), L), jac=True, method="L-BFGS-B",
                           options=dict(maxiter=20000, maxfun=40000, ftol=1e-30, gtol=1e-10))
            p = Packing(np.mod(res.x.reshape(-1, 3), L), d, L, dict(seed=seed, attempts=attempt))
            if p.min_gap() >= gap * d.min():
                return p
            x0 = res.x
    raise RuntimeError(f"no overlap-free packing at porosity {porosity:g} after {max_tries} tries")


def bed(packing, layers=1):
    """Pellets of an open bed: x, y in [0, L] (cut by the side planes), z in [0, layers * L] (whole pellets).

    Adds the periodic copies that reach into the domain from the sides; along z every pellet whose
    centre lies in the bed is kept whole. Returns centres and diameters.
    """
    L, c, d = packing.L, packing.centres, packing.diameters
    cs, ds = [], []
    for kz in range(layers):
        for kx in (-1, 0, 1):
            for ky in (-1, 0, 1):
                q = c + L * np.array([kx, ky, kz])
                r = d[:, None] / 2.0
                keep = np.all((q[:, :2] > -r) & (q[:, :2] < L + r), axis=1)
                cs.append(q[keep])
                ds.append(d[keep])
    return np.concatenate(cs), np.concatenate(ds)


def slab_porosity(centres, diameters, L, z0, z1, n=160):
    """Porosity of the box [0, L]^2 x [z0, z1], by sampling on a regular grid of n points per L."""
    h = L / n
    x = (np.arange(n) + 0.5) * h
    z = z0 + (np.arange(max(1, int(round((z1 - z0) / h)))) + 0.5) * h
    solid = np.zeros((n, n, len(z)), bool)
    for c, dia in zip(centres, diameters):
        r = dia / 2.0
        sx, sy, sz = (slice(*np.searchsorted(a, (q - r, q + r))) for a, q in zip((x, x, z), c))
        solid[sx, sy, sz] |= ((x[sx, None, None] - c[0]) ** 2 + (x[None, sy, None] - c[1]) ** 2
                              + (z[None, None, sz] - c[2]) ** 2) < r * r
    return 1.0 - float(solid.mean())
