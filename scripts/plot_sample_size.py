"""Picture of the sample-size study: results/sample_size.jsonl -> figures/sample_size.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK, MUTED, BLUE = "#1f2328", "#6b7280", "#2a78d6"


def main():
    with open(os.path.join(ROOT, "results", "sample_size.jsonl")) as fh:
        rows = [json.loads(q) for q in fh]
    sizes = sorted({r["L"] for r in rows})
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, title, ref in zip(axes, ("A", "B", "Sh"),
                                   ("Viscous constant A", "Inertial constant B", "Film coefficient Sh at Re near 40"),
                                   (150.0, 1.75, None)):
        for L in sizes:
            x = np.array([r[key] for r in rows if r["L"] == L])
            at = L + np.linspace(-0.22, 0.22, len(x))
            ax.plot(at, x, "o", ms=5, color=BLUE, alpha=0.45, mec="none", label="one random packing" if L == 2 else None)
            ax.errorbar(L, x.mean(), x.std(ddof=1), fmt="_", ms=26, mew=2.2, color=INK, lw=1.6, capsize=4,
                        label="mean and standard deviation" if L == 2 else None)
            ax.annotate(f"±{100 * x.std(ddof=1) / x.mean():.0f} %", (L, 0.02), xycoords=("data", "axes fraction"), ha="center",
                        color=MUTED)
        if ref:
            ax.axhline(ref, color="#e34948", lw=1.2, ls="--", label="Ergun (1952)")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.1 * (hi - lo), hi)
        ax.set_xticks(sizes, [f"{L}\n{next(r['n'] for r in rows if r['L'] == L)}" for L in sizes])
        ax.set_xlabel("edge of the box (pellet diameters)\nnumber of pellets")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "sample_size.png"), dpi=150)


if __name__ == "__main__":
    main()
