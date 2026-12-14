"""Bayesian calibration of the two Ergun constants on the batch -> figures/bayes.png, results/bayes.json

    python scripts/bayes_ergun.py

Model (hierarchical): every bed i has its own constants, drawn from a common population,

    friction_ij = A_i + B_i x_ij + noise,   x = Re / (1 - porosity)
    (A_i, B_i) ~ Normal((A, B), S)          S: scatter between random packings
    noise      ~ Normal(0, (s friction)^2)  s: what a straight line cannot describe

The four gas speeds of one bed share one packing, so they are not independent data; the model knows that through A_i, B_i,
which are integrated out exactly. The six unknowns left (A, B, two standard deviations, their correlation, s) are sampled with
an adaptive Metropolis algorithm. Every fourth bed is left out of the fit and predicted afterwards.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bedflow import gas                                             # noqa: E402

INK, MUTED, BLUE, RED = "#1f2328", "#6b7280", "#2a78d6", "#e34948"
PRIOR = (150.0, 50.0), (1.75, 0.5)                                  # mean and standard deviation of A and B: Ergun, wide


def load():
    rows = []
    for path in glob.glob(os.path.join(ROOT, "results", "batch_*of*.jsonl")):
        with open(path) as fh:
            rows += [r for r in map(json.loads, fh) if "same_as" not in r]
    rows.sort(key=lambda r: r["id"])
    col = lambda k: np.array([[q[k] for q in r["runs"]] for r in rows])
    eps = np.array([r["porosity"] for r in rows])
    return np.array([r["id"] for r in rows]), eps, col("Re") / (1.0 - eps)[:, None], col("friction"), col("steady")


def spread(q):
    """Covariance of (A_i, B_i) from log sd_A, log sd_B and the transformed correlation."""
    a, b, c = np.exp(q[2]), np.exp(q[3]), np.tanh(q[4])
    return np.array([[a * a, a * b * c], [a * b * c, b * b]])


def log_posterior(q, X, y, ok):
    lp = -0.5 * (((q[0] - PRIOR[0][0]) / PRIOR[0][1]) ** 2 + ((q[1] - PRIOR[1][0]) / PRIOR[1][1]) ** 2)
    sd = np.exp(q[[2, 3, 5]])
    # half-normal priors on the three standard deviations (with the Jacobian of the log), flat one on the correlation
    lp += -0.5 * np.sum((sd / (30.0, 0.5, 0.05)) ** 2) + q[2] + q[3] + q[5] + np.log1p(-np.tanh(q[4]) ** 2)
    noise = np.where(ok, (sd[2] * y) ** 2, 1e12)                    # runs that never became steady carry no weight
    V = X @ spread(q) @ X.transpose(0, 2, 1) + noise[:, :, None] * np.eye(y.shape[1])
    R = np.linalg.cholesky(V)
    z = np.linalg.solve(R, (y - X @ q[:2])[:, :, None])
    return lp - 0.5 * np.sum(z ** 2) - np.sum(np.log(np.diagonal(R, axis1=1, axis2=2)))


def sample(X, y, ok, steps=20000, burn=5000, seed=0):
    rng = np.random.default_rng(seed)
    q = np.array([150.0, 1.75, np.log(10.0), np.log(0.1), 0.0, np.log(0.01)])
    q += rng.normal(size=6) * (15.0, 0.2, 0.3, 0.3, 0.3, 0.3)       # every chain starts somewhere else
    C, lp, out, taken = np.diag([1.0, 0.01, 0.1, 0.1, 0.1, 0.1]) ** 2, log_posterior(q, X, y, ok), [], 0
    for m in range(steps):
        if m in (500, 1000, 2000, 3500):                            # learn the shape of the target, then keep it fixed
            C = np.cov(np.array(out[m // 2:]).T) + 1e-10 * np.eye(6)
        new = rng.multivariate_normal(q, 2.38 ** 2 / 6 * C)
        lq = log_posterior(new, X, y, ok)
        if np.log(rng.random()) < lq - lp:
            q, lp = new, lq
            taken += m >= burn
        out.append(q)
    return np.array(out[burn:]), taken / (steps - burn)


def r_hat(c):
    """Gelman-Rubin: 1 when all chains agree (c: chains, steps, parameters; every chain is split in two)."""
    c = np.concatenate(np.split(c[:, :c.shape[1] // 2 * 2], 2, axis=1))
    W, n = c.var(1, ddof=1).mean(0), c.shape[1]
    return np.sqrt((n - 1) / n + c.mean(1).var(0, ddof=1) / W)


def predict(q, x, rng):
    """Friction of a new random bed at x (any shape), one draw per posterior sample: (samples, ...)."""
    out = []
    for s in q:
        a, b = rng.multivariate_normal(s[:2], spread(s))
        out.append((a + b * x) * (1.0 + np.exp(s[5]) * rng.normal(size=np.shape(x))))
    return np.array(out)


def main():
    ids, eps, x, y, ok = load()
    X = np.stack([np.ones_like(x), x], -1)
    out = ids % 4 == 3
    chains, rate = zip(*(sample(X[~out], y[~out], ok[~out], seed=s) for s in range(4)))
    chains = np.array(chains)
    q = chains.reshape(-1, 6)
    nat = np.c_[q[:, :2], np.exp(q[:, 2:4]), np.tanh(q[:, 4]), np.exp(q[:, 5])]
    res = dict(beds_fit=int((~out).sum()), beds_left_out=int(out.sum()), acceptance=[round(float(r), 2) for r in rate],
               r_hat=float(r_hat(chains).max()))
    for n, v in zip(("A", "B", "sd_A", "sd_B", "correlation", "noise"), nat.T):
        res[n] = dict(mean=float(v.mean()), sd=float(v.std()), low=float(np.quantile(v, 0.025)), high=float(np.quantile(v, 0.975)))

    rng = np.random.default_rng(1)
    few = q[rng.choice(len(q), 4000, replace=False)]
    new = np.stack([predict(few, v, rng) for v in x[out]], 1)       # samples, beds, speeds
    lo, mid, hi = np.quantile(new, (0.025, 0.5, 0.975), axis=0)
    t, good = y[out], ok[out]
    inside = (t > lo) & (t < hi)
    l5, h5 = np.quantile(new, (0.25, 0.75), axis=0)
    res["test"] = dict(points=int(good.sum()), inside_95=float(inside[good].mean()),
                       inside_50=float(((t > l5) & (t < h5))[good].mean()),
                       beds_all_inside=int((inside | ~good).all(1).sum()),
                       rms_error_percent=float(100 * np.sqrt(np.mean((mid / t - 1)[good] ** 2))),
                       rms_error_ergun_percent=float(100 * np.sqrt(np.mean(((150 + 1.75 * x[out]) / t - 1)[good] ** 2))))

    # the same test four times, so that every bed is left out once
    hit = np.zeros(y.shape, bool)
    for k in range(4):
        m = ids % 4 == k
        c, _ = sample(X[~m], y[~m], ok[~m], steps=12000, seed=10 + k)
        v = np.stack([predict(c[::5], w, rng) for w in x[m]], 1)
        a, b = np.quantile(v, (0.025, 0.975), axis=0)
        hit[m] = (y[m] > a) & (y[m] < b)
    res["all_beds_in_turn"] = dict(points=int(ok.sum()), inside_95=float(hit[ok].mean()), beds_all_inside=int((hit | ~ok).all(1).sum()),
                                   beds=len(ids))

    # an example in real units: 12 mm pellets, H2 at 1173 K and 1 bar, porosity 0.42
    T, P, d, e = 1173.0, 1e5, 0.012, 0.42
    rho, mu = gas.density(T, P), gas.viscosity(T)
    U = np.linspace(0.1, 4.5, 45)
    unit = mu * (1 - e) ** 2 * U / (e ** 3 * d ** 2)
    xx = rho * U * d / mu / (1 - e)
    box = predict(few, xx, rng) * unit
    mean = (few[:, :1] + few[:, 1:2] * xx) * unit
    at = int(np.argmin(abs(U - 1.5)))
    res["example"] = dict(U=float(U[at]), Re=float(xx[at] * (1 - e)), ergun=float(((150 + 1.75 * xx) * unit)[at]),
                          one_box=np.quantile(box[:, at], (0.025, 0.5, 0.975)).tolist(),
                          average_bed=np.quantile(mean[:, at], (0.025, 0.5, 0.975)).tolist())
    limit = 1.1 * np.median(box[:, at])
    res["example"].update(limit=float(limit), chance_above_limit=float((box[:, at] > limit).mean()))
    print(json.dumps(res, indent=1))
    with open(os.path.join(ROOT, "results", "bayes.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    ax = axes[0]
    s = np.linspace(0, 2 * np.pi, 200)
    for k, name in ((2.0, "belief before: Ergun, wide"),):
        ax.fill(PRIOR[0][0] + k * PRIOR[0][1] * np.cos(s), PRIOR[1][0] + k * PRIOR[1][1] * np.sin(s), color="#e5e7eb", label=name)
    own = np.array([np.polyfit(a, b, 1) for a, b in zip(x[~out], y[~out])])
    ax.plot(own[:, 1], own[:, 0], "o", ms=4, color=BLUE, alpha=0.5, mec="none", label="single beds")
    ax.plot(few[:, 0], few[:, 1], ".", ms=1.5, color=INK, alpha=0.3)
    ax.plot([], [], "o", ms=5, color=INK, label="belief after: average bed")
    ax.plot(150, 1.75, "x", ms=9, mew=2.2, color=RED, label="Ergun (1952)")
    ax.set(xlabel="viscous constant A", ylabel="inertial constant B", xlim=(40, 260), ylim=(0.6, 3.9))
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("What the simulations teach about A and B", loc="left", fontweight="bold", fontsize=10)

    ax = axes[1]
    g = good
    ax.errorbar(t[g], mid[g], [mid[g] - lo[g], hi[g] - mid[g]], fmt="o", ms=4, color=BLUE, ecolor="#a9c8ee", elinewidth=1.2, mec="none")
    line = np.array([140, 430])
    ax.plot(line, line, color=INK, lw=1.2)
    ax.set(xlabel="simulated (scaled pressure drop)", ylabel="predicted, with 95 % range", xlim=line, ylim=line)
    ax.text(0.97, 0.05, f"{out.sum()} beds the fit never saw:\n{100 * res['test']['inside_95']:.0f} % of the points\nare in the 95 % range\n\n"
            f"every bed left out once:\n{100 * res['all_beds_in_turn']['inside_95']:.0f} % inside", transform=ax.transAxes, va="bottom", ha="right")
    ax.set_title("Test on beds left out of the fit", loc="left", fontweight="bold", fontsize=10)

    ax = axes[2]
    a, b, c = np.quantile(box, (0.025, 0.5, 0.975), axis=0)
    ax.fill_between(U, a, c, color="#cfe0f6", lw=0, label="one small bed (4 diameters): 95 % range")
    a, b, c = np.quantile(mean, (0.025, 0.5, 0.975), axis=0)
    ax.fill_between(U, a, c, color=BLUE, lw=0, label="average bed: 95 % range")
    ax.plot(U, (150 + 1.75 * xx) * unit, color=RED, lw=1.5, ls="--", label="Ergun (1952)")
    ax.set(xlabel="gas speed (m/s)", ylabel="pressure drop (Pa per m of bed)", xlim=(0, 4.5), ylim=(0, None))
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Prediction in real units", loc="left", fontweight="bold", fontsize=10)
    ax.text(0.97, 0.05, "12 mm pellets, porosity 0.42\nH2 at 900 °C and 1 bar", transform=ax.transAxes, ha="right", color=MUTED)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "bayes.png"), dpi=150)


if __name__ == "__main__":
    main()
