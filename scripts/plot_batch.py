"""Picture of the batch: results/batch_*.jsonl -> figures/batch.png, and the numbers quoted in the README."""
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
from bedflow.correlations import bed_sherwood_gnielinski, bed_sherwood_wakao      # noqa: E402
from bedflow.packing import random_packing                          # noqa: E402

INK, MUTED, BLUE, ORANGE, RED = "#1f2328", "#6b7280", "#2a78d6", "#eb6834", "#e34948"
SC, GAP = 1.08, 0.05


def straight_gap(p, n=160):
    """Radius of the widest straight line of sight along the flow, in pellet diameters (negative: none)."""
    xy = (np.arange(n) + 0.5) * p.L / n
    at = np.stack(np.meshgrid(xy, xy, indexing="ij"), -1)
    free = np.full((n, n), np.inf)
    for c, d in zip(p.centres, p.diameters):
        v = at - c[:2]
        v -= p.L * np.round(v / p.L)
        free = np.minimum(free, np.hypot(v[..., 0], v[..., 1]) - d / 2)
    return free.max()


def main():
    rows = {}
    for path in glob.glob(os.path.join(ROOT, "results", "batch_*of*.jsonl")):
        with open(path) as fh:
            rows.update((r["id"], r) for r in map(json.loads, fh))
    beds = [r for r in rows.values() if "same_as" not in r]
    col = lambda k: np.array([[q.get(k, np.nan) for q in r["runs"]] for r in beds])
    eps, cv = np.array([r["porosity"] for r in beds]), np.array([r["cv_got"] for r in beds])
    Re, f, Sh = col("Re"), col("friction"), col("Sh")
    x = Re / (1.0 - eps)[:, None]
    B, A = np.array([np.polyfit(a, b, 1) for a, b in zip(x, f)]).T
    gap = np.array([straight_gap(random_packing(r["porosity"], 4.0, size_cv=r["size_cv"], seed=r["seed"])) for r in beds])
    open_ = gap > GAP
    print(f"{len(beds)} beds  A {A.mean():.0f} +- {A.std(ddof=1):.0f}  B {B.mean():.2f} +- {B.std(ddof=1):.2f}")
    print("CFD against Ergun, %:", (100 * (f / (150 + 1.75 * x) - 1)).mean(0).round(1))
    print("around the mean line, sd in %:", (100 * (f / (A.mean() + B.mean() * x) - 1)).std(0, ddof=1).round(1))
    wakao = 2.0 + 1.1 * SC ** (1 / 3) * Re ** 0.6
    print(f"straight gap > {GAP} d: {open_.sum()} beds. Sh / Wakao, median with and without:",
          np.nanmedian((Sh / wakao)[open_], 0).round(2), np.nanmedian((Sh / wakao)[~open_], 0).round(2))
    fine = [(r, rows[r["same_as"]]) for r in rows.values() if "same_as" in r]
    for k in ("friction", "Sh"):
        g = [[100 * (a[k] / b[k] - 1) if k in a else np.nan for a, b in zip(r["runs"], q["runs"])] for r, q in fine]
        print(f"finer grid changes {k} by, %:", np.mean(g, 0).round(1))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    ax = axes[0]
    ax.plot(x.ravel(), f.ravel(), "o", ms=4, color=BLUE, alpha=0.4, mec="none", label="one bed at one gas speed")
    t = np.linspace(0, 150, 2)
    ax.plot(t, A.mean() + B.mean() * t, color=INK, lw=1.8, label=f"mean of the beds: {A.mean():.0f} + {B.mean():.2f} x")
    ax.plot(t, 150 + 1.75 * t, color=RED, lw=1.5, ls="--", label="Ergun (1952): 150 + 1.75 x")
    ax.set(xlabel="x = Re / (1 - porosity)", ylabel="scaled pressure drop", xlim=(0, 150), ylim=(0, None))
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("All beds follow the Ergun form", loc="left", fontweight="bold", fontsize=10)

    ax = axes[1]
    drop = lambda a, b, e, R=30.0: (a + b * R / (1 - e)) * (1 - e) ** 2 / e ** 3
    mid = drop(A.mean(), B.mean(), 0.45)
    s = ax.scatter(eps, drop(A, B, eps) / mid, c=100 * cv, cmap="Blues", vmin=-6, s=26, edgecolor=MUTED, lw=0.4)
    e = np.linspace(0.4, 0.5, 60)
    ax.plot(e, drop(A.mean(), B.mean(), e) / mid, color=INK, lw=1.6)
    fig.colorbar(s, ax=ax, label="pellet size spread (%)", boundaries=np.linspace(0, 24, 100), ticks=range(0, 25, 4))
    ax.set(xlabel="porosity", ylabel="pressure drop at Re 30 (porosity 0.45 = 1)")
    ax.set_title("Porosity matters, size spread hardly", loc="left", fontweight="bold", fontsize=10)

    ax = axes[2]
    for m, c, name in ((~open_, BLUE, "no wide straight gap"), (open_, ORANGE, "straight gap through the box")):
        ax.plot(Re[m][:, 1:].ravel(), Sh[m][:, 1:].ravel(), "o", ms=4, color=c, alpha=0.55, mec="none", label=f"{name} ({m.sum()} beds)")
    t = np.linspace(7, 76, 80)
    ax.plot(t, [bed_sherwood_gnielinski(q, SC, 0.45) for q in t], color=MUTED, lw=1.4, ls="--", label="Gnielinski")
    ax.plot(t, [bed_sherwood_wakao(q, SC) for q in t], color=INK, lw=1.4, label="Wakao & Kagei (1982)")
    ax.set(xlabel="Re", ylabel="Sherwood number", ylim=(0, None), xlim=(0, 78))
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("H2O transfer is low where a gap runs through", loc="left", fontweight="bold", fontsize=10)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "batch.png"), dpi=150)


if __name__ == "__main__":
    main()
