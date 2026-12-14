"""Reduce one bed with hydrogen and picture it -> figures/reduction.png

    python scripts/plot_reduction.py --gpu [--re 20] [--porosity 0.42] [--L 3] [--layers 2] [--cells-per-d 24]

The result is kept in results/reduction_*.npz, so a second call only redraws.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.patches import Circle                               # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bedflow.bed_flow import solve_bed                              # noqa: E402
from bedflow.packing import random_packing                          # noqa: E402
from bedflow.pellet import Pellets, reduce_bed                      # noqa: E402
from bedflow.transport import Vapour                                # noqa: E402

INK, MUTED = "#1f2328", "#6b7280"
STAGES = (0.25, 0.5, 0.75)


def solve(a, p, q):
    path = os.path.join(ROOT, "results", f"reduction_e{a.porosity:g}_L{a.L:g}x{a.layers}_s{a.seed}_Re{a.re:g}_"
                                         f"c{a.cells_per_d}.npz")
    if not os.path.exists(path):
        r, f = solve_bed(p, a.re, a.cells_per_d, gpu=a.gpu)
        print({k: v for k, v in r.items() if k != "u_side"}, flush=True)
        v = Vapour(f, p.centres, p.diameters, q.Sc, a.layers, 0.0, 1.0)
        v.run()
        Sh = v.sherwood()
        v = Vapour(f, p.centres, p.diameters, q.Sc, a.layers, 0.0, q.Y_eq)
        out = reduce_bed(v, q, log=lambda s: print(f"{s['t'] / 60:6.2f} min  reduced {s['mean']:.3f}  "
                                                   f"H2O at the outlet {s['Y_out']:.3f}", flush=True))
        X, t = np.array([s["X"] for s in out]), np.array([s["t"] for s in out])
        j = f.n[1] // 2
        cuts = np.array([out[int(np.argmin([abs(s["mean"] - x) for s in out]))]["Y"][:, j] for x in STAGES])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, t=t, X=X, mean=[s["mean"] for s in out], Y_out=[s["Y_out"] for s in out],
                            cuts=cuts.astype(np.float32), ids=v.ids, z=v.z, whole=v.whole, Sh=Sh, Re=r["Re"])
    with np.load(path) as m:
        return {k: m[k] for k in m.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--re", type=float, default=20.0)
    ap.add_argument("--porosity", type=float, default=0.42)
    ap.add_argument("--L", type=float, default=3.0)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cells-per-d", type=int, default=24)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    p, q = random_packing(a.porosity, a.L, seed=a.seed), Pellets()
    m = solve(a, p, q)
    L, Lz, t, X = p.L, p.L * a.layers, m["t"] / 60.0, m["X"]
    h = L / m["cuts"].shape[1]
    yj = (m["cuts"].shape[1] // 2 + 0.5) * h

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED})
    fig = plt.figure(figsize=(13, 8.6))
    left = fig.add_gridspec(3, 1, left=0.05, right=0.50, top=0.94, bottom=0.2, hspace=0.3)
    bars = fig.add_gridspec(1, 2, left=0.05, right=0.50, top=0.11, bottom=0.09, wspace=0.12)
    right = fig.add_gridspec(2, 1, left=0.60, right=0.97, top=0.94, bottom=0.07, hspace=0.32)

    gas, ore = plt.get_cmap("Blues"), plt.get_cmap("Oranges_r")
    norm = plt.Normalize(0, 1)
    for s, stage in enumerate(STAGES):
        ax = fig.add_subplot(left[s])
        i = int(np.argmin(abs(m["mean"] - stage)))
        im = ax.imshow(100 * m["cuts"][s], origin="lower", extent=(0, Lz, 0, L), cmap=gas, vmin=0, vmax=100 * q.Y_eq,
                       interpolation="nearest")
        for ident, z, x in zip(m["ids"], m["z"], X[i]):
            c, d = p.centres[ident % len(p.centres)], p.diameters[ident % len(p.centres)]
            for sy in (-L, 0, L):
                o = abs(c[1] + sy - yj)
                if o < d / 2:
                    for sx in (-L, 0, L):
                        ax.add_patch(Circle((z, c[0] + sx), np.sqrt(d * d / 4 - o * o), fc=ore(0.15 + 0.75 * x),
                                            ec="white", lw=0.8))
        ax.set(xlim=(0, Lz), ylim=(0, L), ylabel="across")
        ax.set_title(f"after {t[i]:.0f} min: {100 * m['mean'][i]:.0f} % of the oxygen removed", loc="left",
                     fontweight="bold", fontsize=10)
    ax.set_xlabel("along the gas flow (pellet diameters); dry H2 enters on the left")
    fig.colorbar(im, cax=fig.add_subplot(bars[0]), orientation="horizontal", label="H2O in the gas (%)")
    part = matplotlib.colors.ListedColormap(ore(np.linspace(0.15, 0.9, 256)))
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 100), part), cax=fig.add_subplot(bars[1]),
                 orientation="horizontal", label="oxygen removed from the pellet (%)")

    ax = fig.add_subplot(right[0])
    pos = plt.get_cmap("viridis_r")
    for k in np.flatnonzero(m["whole"]):
        ax.plot(t, 100 * X[:, k], color=pos(0.1 + 0.9 * m["z"][k] / Lz), lw=0.9)
    ax.plot(t, 100 * m["mean"], color=INK, lw=2.4, label="whole bed")
    x = np.linspace(0, 0.99, 200)
    ax.plot(q.lone_pellet(x, float(m["Sh"])) / 60.0, 100 * x, color="#e34948", lw=2, ls="--",
            label="one pellet in dry H2")
    ax.set(xlabel="time (min)", ylabel="oxygen removed (%)", xlim=(0, t[-1]), ylim=(0, 101))
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Every pellet (thin lines) has its own history", loc="left", fontweight="bold", fontsize=10)
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, Lz), matplotlib.colors.ListedColormap(
        pos(np.linspace(0.1, 1, 256)))), ax=ax, label="place along the flow (diameters)", pad=0.02)

    bx = fig.add_subplot(right[1])
    bx.plot(t, 100 * m["Y_out"], color="#2a78d6", lw=2)
    bx.axhline(100 * q.Y_eq, color=MUTED, lw=1, ls="--")
    bx.text(t[-1], 100 * q.Y_eq + 0.6, "limit: the gas cannot reduce FeO any more", color=MUTED, ha="right")
    bx.set(xlabel="time (min)", ylabel="H2O in the gas that leaves (%)", xlim=(0, t[-1]), ylim=(0, 100 * q.Y_eq + 5))
    bx.set_title("The gas leaves drier as the bed is used up", loc="left", fontweight="bold", fontsize=10)
    for c in (ax, bx):
        for side in ("top", "right"):
            c.spines[side].set_visible(False)

    t95 = np.array([np.interp(0.95, X[:, k], t) if X[-1, k] >= 0.95 else np.nan for k in range(X.shape[1])])
    w = m["whole"]
    print(f"Re {float(m['Re']):.1f} = {float(m['Re']) * q.nu / q.d:.2f} m/s  Sh {float(m['Sh']):.2f}  "
          f"bed 50 % at {np.interp(0.5, m['mean'], t):.1f} min, 95 % at {np.interp(0.95, m['mean'], t):.1f} min  "
          f"one pellet 95 % at {q.lone_pellet(0.95, float(m['Sh'])) / 60:.1f} min  "
          f"pellets 95 %: first {np.nanmin(t95[w]):.1f} min, not done {np.isnan(t95[w]).sum()} of {w.sum()}")
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "reduction.png"), dpi=150)


if __name__ == "__main__":
    main()
