"""In-house solver for the incompressible Navier-Stokes equations around fixed solids.

    du/dt + div(u u) = -grad p + nu lap(u) + g ,   div u = 0 ,   u = wall velocity on the solids

p is the kinematic pressure (p / rho) and g a uniform driving force, i.e. minus the mean pressure gradient / rho.

Discretisation
  grid      uniform cubic cells, staggered (MAC): pressure in the cell centres, velocities on the faces
  space     finite volume, second-order central convection and diffusion
  solids    a face is closed if its centre lies in a solid. Next to a wall the viscous flux uses the exact
            distance to the surface, so a sphere is not treated as a staircase by the viscous term
  time      Adams-Bashforth convection, explicit Euler diffusion, implicit wall friction
  pressure  incremental projection, conjugate gradients with a Jacobi preconditioner

The steady state does not depend on the time step. All directions are periodic; walls are solids.
The loops are in kernels_cpu.py (numba) and kernels_gpu.py (CuPy); Flow(..., gpu=True) picks the GPU.
"""
import math

import numpy as np
from numba import njit

from . import kernels_cpu


# ---------------------------------------------------------------- geometry
@njit(cache=True)
def _mark_spheres(owner, centres, radii, n, h):
    """owner[a, i, j, k] <- index of the sphere that contains the centre of face a of cell (i, j, k)."""
    for m in range(len(radii)):
        r = radii[m] / h
        for a in range(3):
            c = centres[m] / h - 0.5
            c[a] += 0.5
            lo, hi = np.ceil(c - r).astype(np.int64), np.floor(c + r).astype(np.int64)
            for i in range(lo[0], hi[0] + 1):
                for j in range(lo[1], hi[1] + 1):
                    for k in range(lo[2], hi[2] + 1):
                        if (i - c[0]) ** 2 + (j - c[1]) ** 2 + (k - c[2]) ** 2 < r * r:
                            owner[a, i % n[0], j % n[1], k % n[2]] = m


@njit(cache=True)
def _sphere_walls(owner, X, centres, radii, n, h):
    """Add 1/theta - 1 for every link from an open face to one inside a sphere (theta: wall distance / h)."""
    for a in range(3):
        for i in range(n[0]):
            for j in range(n[1]):
                for k in range(n[2]):
                    if owner[a, i, j, k] >= 0:
                        continue
                    for b in range(3):
                        for sg in (-1, 1):
                            nb = [i, j, k]
                            nb[b] = (nb[b] + sg) % n[b]
                            m = owner[a, nb[0], nb[1], nb[2]]
                            if m < 0:
                                continue
                            x = np.array([i + 0.5, j + 0.5, k + 0.5])
                            x[a] -= 0.5
                            rel = x - centres[m] / h
                            for q in range(3):
                                rel[q] -= n[q] * np.round(rel[q] / n[q])
                            along = -sg * rel[b]                    # > 0: the centre lies ahead
                            off2 = rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2 - rel[b] ** 2
                            theta = along - math.sqrt(max((radii[m] / h) ** 2 - off2, 0.0))
                            X[a, i, j, k] += 1.0 / min(max(theta, 1e-4), 1.0) - 1.0


# ---------------------------------------------------------------- solver
class Flow:
    """Flow in a periodic box of n = (nx, ny, nz) cubic cells of edge h.

    Usage: create, add solids (walls, spheres), then step() or run(). Put thin directions first (nx = 1 for
    plane flow), because the grid lines along z are the vectorised ones.
    """

    def __init__(self, n, h, nu, g=(0.0, 0.0, 0.0), convection=True, cg_tol=0.1, cg_max=2000,
                 gpu=False, threads=None):
        if gpu:
            from . import kernels_gpu
            self.k = kernels_gpu
        else:
            self.k = kernels_cpu
        self.n, self.h, self.nu = tuple(int(q) for q in n), float(h), float(nu)
        self.g = np.array(g, float)
        self.convection, self.cg_tol, self.cg_max = convection, cg_tol, cg_max
        self.full = tuple(q + 2 for q in self.n)
        size = int(np.prod(self.full))
        self.owner = np.full((3, *self.n), -1, np.int64)            # -1 open, >= 0 sphere, -2 wall
        self.x_wall, self.s_wall = np.zeros((3, *self.n)), np.zeros((3, *self.n))
        self.relax, self.target = np.zeros((3, *self.n)), np.zeros((3, *self.n))
        self.U, self.Uo, self.C, self.Co = (self.k.xp.zeros((3, size)) for _ in range(4))
        self.p, self.phi, self.div, self.q, self.Aq = (self.k.xp.zeros(size) for _ in range(5))
        self.t, self.steps, self.cg_iters, self.dt_old, self.umax = 0.0, 0, 0, None, 0.0
        self.threads = threads
        self.ready = False

    # ---- geometry
    def coords(self, a):
        """Coordinates of the velocity points of component a (a = None: cell centres), broadcastable."""
        out = []
        for b in range(3):
            x = (np.arange(self.n[b]) + (0.0 if a == b else 0.5)) * self.h
            out.append(x.reshape([-1 if q == b else 1 for q in range(3)]))
        return out

    def walls(self, axis, lo, hi, u_lo=(0, 0, 0), u_hi=(0, 0, 0)):
        """Solid outside lo < x[axis] < hi; the two walls may slide with velocity u_lo, u_hi."""
        for a in range(3):
            x = np.broadcast_to(self.coords(a)[axis], self.n)
            tl, th = (x - lo) / self.h, (hi - x) / self.h
            tl, th = (np.where(abs(t - 1.0) < 1e-9, 1.0, t) for t in (tl, th))
            for t, uw in ((tl, u_lo), (th, u_hi)):
                near = (t > 1e-9) & (t <= 1.0) & (np.minimum(tl, th) > 1e-9)
                self.x_wall[a][near] += 1.0 / t[near] - 1.0
                self.s_wall[a][near] += uw[a] / t[near]
            self.owner[a][np.minimum(tl, th) <= 1e-9] = -2
        self.ready = False

    def spheres(self, centres, diameters):
        c, r = np.atleast_2d(np.asarray(centres, float)), np.atleast_1d(np.asarray(diameters, float)) / 2.0
        n = np.array(self.n)
        _mark_spheres(self.owner, c, r, n, self.h)
        _sphere_walls(self.owner, self.x_wall, c, r, n, self.h)
        self.ready = False

    def sponge(self, mask, rate, velocity):
        """Pull the flow towards `velocity` at `rate` (1/s) where mask(x, y, z) is true: inflow and outflow."""
        for a in range(3):
            m = np.broadcast_to(mask(*self.coords(a)), self.n) & (self.owner[a] == -1)
            self.relax[a][m], self.target[a][m] = rate, velocity[a]
        self.ready = False

    def _flat(self, f):
        return self.k.xp.asarray(np.pad(f, 1, mode="wrap").ravel())

    def _setup(self):
        k = self.h ** 2 / self.nu
        is_open = self.owner == -1
        self.opn = self.k.xp.stack([self._flat(q) for q in is_open.astype(float)])
        self.X = self.k.xp.stack([self._flat(q) for q in self.x_wall + k * self.relax])
        self.S = self.k.xp.stack([self._flat(q) for q in self.s_wall + k * self.relax * self.target])
        diag = sum(is_open[a].astype(float) + np.roll(is_open[a], -1, a) for a in range(3))
        self.minv = self._flat(np.where(diag > 0, 1.0 / np.maximum(diag, 1.0), 0.0))
        self.cells = int((diag > 0).sum())
        self.U *= self.opn
        self.ready = True

    # ---- time stepping
    def set_velocity(self, *fields):
        """Start from fields given at the velocity points (arrays or numbers)."""
        for a, f in enumerate(fields):
            self.U[a] = self._flat(np.broadcast_to(f, self.n))
        self.umax = float(sum(abs(q).max() for q in self.U))
        self.ready = False

    def time_step(self, cfl=0.35, diffusion=0.8):
        dt = diffusion * self.h ** 2 / (6.0 * self.nu)
        return min(dt, cfl * self.h / self.umax) if self.convection and self.umax > 0 else dt

    def step(self, dt=None):
        if not self.ready:
            self._setup()
        self.k.use_threads(self.div.size, self.threads)
        dt = dt or self.time_step()
        n, h = self.n, self.h
        r = dt / self.dt_old if self.dt_old else 0.0
        w1, w0 = (1.0 + 0.5 * r, -0.5 * r) if self.convection else (0.0, 0.0)
        self.k.predict(self.U, self.Uo, self.C, self.Co, self.p, self.opn, self.X, self.S, self.g,
                       self.nu, h, dt, w1, w0, *n)
        self.U, self.Uo, self.C, self.Co = self.Uo, self.U, self.Co, self.C
        for a in range(3):
            self.k.wrap(self.U[a], *n)
        self.k.divergence(self.U, self.div, h, *n)
        self._project(dt)
        for a in range(3):
            self.k.wrap(self.U[a], *n)
        self.k.wrap(self.p, *n)
        self.t, self.steps, self.dt_old = self.t + dt, self.steps + 1, dt

    def _project(self, dt):
        """Solve lap(phi) = div(u) / dt, then correct velocity and pressure."""
        n = self.n
        r = self.div                                                # -h^2 div / dt, the residual for phi = 0
        r *= -self.h ** 2 / dt
        self.phi[:] = 0.0
        self.q[:] = 0.0
        rz = self.k.cg_update(self.phi, r, self.q, self.q, self.minv, 0.0, *n)
        if not np.isfinite(rz) or self.umax > 1e100:
            raise FloatingPointError(f"the flow blew up at step {self.steps}; use a smaller time step")
        # stop at a small fraction of the starting divergence, or at round-off level of the velocity
        floor = self.cells * (1e-11 * max(self.umax, 1e-300) * self.h / dt) ** 2
        stop, beta, it = max(self.cg_tol ** 2 * rz, floor), 0.0, 0
        while rz > stop and it < self.cg_max:
            self.k.cg_direction(self.q, r, self.minv, beta)
            alpha = rz / self.k.apply(self.q, self.Aq, self.opn, *n)
            old = rz
            rz = self.k.cg_update(self.phi, r, self.q, self.Aq, self.minv, alpha, *n)
            beta, it = rz / old, it + 1
        self.cg_iters += it
        self.k.wrap(self.phi, *n)
        self.umax = self.k.correct(self.U, self.p, self.phi, self.opn, dt, self.h, *n)

    def run(self, t_ref, tol=1e-4, every=50, max_steps=200000, dt=None, log=None):
        """Step until the flow is steady: relative change of the velocity field per time t_ref below tol.

        t_ref is the time the flow needs to settle. Returns True if steady, False if max_steps was reached.
        t_ref may be a function of the solver.
        """
        norm = self.k.xp.linalg.norm
        while self.steps < max_steps:
            before, t0 = self.U.copy(), self.t
            for _ in range(every):
                self.step(dt)
            size = float(norm(self.U))
            ref = t_ref(self) if callable(t_ref) else t_ref
            rate = float(norm(self.U - before)) / max(size, 1e-300) * ref / (self.t - t0)
            if log:
                log(self, rate)
            if rate < tol:
                return True
        return False

    # ---- results
    def field(self, f):
        return self.k.to_numpy(f.reshape(self.full)[1:-1, 1:-1, 1:-1])

    def velocity(self, a):
        """Component a on its own faces (the low side of each cell)."""
        return self.field(self.U[a])

    def mean_velocity(self):
        """Superficial velocity: the average over the whole box, solids included."""
        return np.array([self.velocity(a).mean() for a in range(3)])

    def force_on_solids(self):
        """Force / rho on all solids once steady: the momentum put in by g and by the sponge.

        The box is periodic, so in the steady state that momentum can only leave through the solids. With a
        mean pressure gradient the solids also feel it directly: add g times the solid volume.
        """
        is_open = self.owner == -1
        return np.array([(is_open[a] * (self.g[a] + self.relax[a] * (self.target[a] - self.velocity(a)))).sum()
                         for a in range(3)]) * self.h ** 3
