"""results/validation.json -> figures/validation.png"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                             # noqa: E402
import numpy as np                                          # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from bedflow.correlations import standard_drag              # noqa: E402
from validate import GHIA                                   # noqa: E402

BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#1f2328", "#6b7280"


def main():
    with open(os.path.join(ROOT, "results", "validation.json")) as f:
        r = json.load(f)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.2))

    a = ax[0, 0]
    for name, color, label in (("channel", BLUE, "channel flow"), ("vortex", ORANGE, "decaying vortex")):
        N, e = np.array([(q["N"], 100 * q["error"]) for q in r[name]]).T
        a.loglog(N, e, "o-", color=color, lw=1.8, ms=6, label=label)
    N = np.array([8.0, 64.0])
    a.loglog(N, 2.2 * (8 / N) ** 2, "--", color=MUTED, lw=1, label="second order")
    a.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    a.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
    a.minorticks_off()
    a.set(xlabel="cells across the channel / vortex pair", ylabel="largest error (%)", title="Exact solutions")
    a.legend(frameon=False)

    a = ax[0, 1]
    q = [q for q in r["cavity"] if q["Re"] == 1000][-1]
    a.plot(np.r_[0, q["u"], 1], np.r_[0, q["y"], 1], color=BLUE, lw=1.8, label=f"this solver, {q['N']} x {q['N']} cells")
    a.plot(GHIA[:, 2], GHIA[:, 0], "o", color=INK, mfc="none", ms=5, label="Ghia et al. (1982)")
    a.set(xlabel="gas speed / lid speed", ylabel="height / cavity height", title="Lid-driven cavity, Re 1000")
    a.legend(frameon=False, loc="lower right")

    a = ax[1, 0]
    best = {q["chi"]: q for q in r["arrays"]}               # the last one of each is the finest
    phi = [np.pi / 6 * c ** 3 for c in best]
    a.semilogy(phi, [q["reference"] for q in best.values()], "o", color=INK, mfc="none", ms=9,
               label="Sangani & Acrivos (1982)")
    a.semilogy(phi, [q["K"] for q in best.values()], "x", color=BLUE, ms=6, mew=1.8, label="this solver")
    for x, q in zip(phi, best.values()):
        a.annotate(f"{100 * q['error']:+.1f} %", (x, q["K"]), (0, -17), textcoords="offset points", ha="center", color=MUTED)
    a.set_yticks([2, 5, 10, 20], ["2", "5", "10", "20"])
    a.minorticks_off()
    a.set(xlabel="solid fraction", ylabel="drag / drag of a lone sphere", ylim=(1.5, 26), xlim=(0, 0.42),
          title="Creeping flow through sphere arrays")
    a.legend(frameon=False, loc="upper left")

    a = ax[1, 1]
    Re = np.geomspace(8, 130, 60)
    a.loglog(Re, [standard_drag(q) for q in Re], color=INK, lw=1.2, label="standard drag curve")
    pts = [q for q in r["sphere"] if q["width"] == 12]
    a.loglog([q["Re"] for q in pts], [q["Cd"] for q in pts], "o", color=BLUE, ms=7, label="this solver, 12 cells per diameter")
    for q in pts:
        a.annotate(f"{100 * q['error']:+.1f} %", (q["Re"], q["Cd"]), (9, 6), textcoords="offset points", color=MUTED)
    a.set_xticks([10, 20, 50, 100], ["10", "20", "50", "100"])
    a.set_yticks([1, 2, 5], ["1", "2", "5"])
    a.minorticks_off()
    a.set(xlabel="Reynolds number", ylabel="drag coefficient", title="One sphere in a stream")
    a.legend(frameon=False)

    for a in ax.flat:
        a.grid(alpha=0.2, lw=0.6)
        title = a.get_title()
        a.set_title("")
        a.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "validation.png"), dpi=150)


if __name__ == "__main__":
    main()
