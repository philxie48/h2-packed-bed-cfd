"""Picture of one packing: the bed in 3D, a cut through it, and porosity along the flow.

    python scripts/plot_packing.py --porosity 0.42 --seed 1        -> figures/packing.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.patches import Circle, Rectangle                    # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bedflow.packing import bed, random_packing, slab_porosity      # noqa: E402

PELLET, EDGE, BLUE, MUTED = "#b5653a", "#6e3a1e", "#2a6fdb", "#6b7280"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--porosity", type=float, default=0.42)
    ap.add_argument("--L", type=float, default=4.0)
    ap.add_argument("--size-cv", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    p = random_packing(a.porosity, a.L, a.size_cv, seed=a.seed)
    c, d = bed(p, layers=2)
    L = p.L

    fig = plt.figure(figsize=(13.5, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 2.1, 1.3])
    ax = fig.add_subplot(gs[0], projection="3d")
    s, t = np.mgrid[0:np.pi:13j, 0:2 * np.pi:25j]
    ball = np.sin(s) * np.cos(t), np.sin(s) * np.sin(t), np.cos(s)
    for q, r in zip(c, d / 2):
        if np.all((q[:2] >= 0) & (q[:2] <= L)):
            ax.plot_surface(*(r * b + o for b, o in zip(ball, q)), color=PELLET, lw=0, shade=True)
    ax.set(xlim=(-0.6, L + 0.6), ylim=(-0.6, L + 0.6), zlim=(-0.6, 2 * L + 0.6))
    ax.set_box_aspect((L + 1.2, L + 1.2, 2 * L + 1.2), zoom=1.05)
    ax.set_axis_off()
    ax.view_init(12, 35)
    ax.set_title("Two copies of one\nperiodic packing", fontsize=10)

    bx = fig.add_subplot(gs[1])
    y = L / 2
    for q, r in zip(c, d / 2):
        if abs(q[1] - y) < r:
            bx.add_patch(Circle((q[2], q[0]), np.sqrt(r * r - (q[1] - y) ** 2), fc=PELLET, ec=EDGE, lw=0.5))
    box = bx.add_patch(Rectangle((-2, 0), 2 * L + 6, L, fill=False, ec="black", lw=1))
    for patch in bx.patches[:-1]:
        patch.set_clip_path(box)
    for z in (0.5 * L, 1.5 * L):
        bx.plot([z, z], [0, L], color=BLUE, lw=1.5, ls="--")
    bx.text(L, -0.25, "pressure drop measured between the dashed planes", color=BLUE, ha="center", va="top", fontsize=8)
    bx.annotate("", (-0.8, L / 2), (-1.8, L / 2), arrowprops=dict(arrowstyle="->", lw=1.5))
    bx.text(-1.3, L / 2 + 0.2, "H$_2$", ha="center")
    bx.set(xlim=(-2.3, 2 * L + 4.3), ylim=(-0.9, L + 0.2), aspect="equal")
    bx.set_axis_off()
    bx.set_title("Cut along the flow", fontsize=10)

    cx = fig.add_subplot(gs[2])
    z = np.arange(-1.0, 2 * L + 1.0, 0.1)
    cx.plot(z + 0.05, [slab_porosity(c, d, L, q, q + 0.1, n=80) for q in z], color=PELLET, lw=1.5)
    cx.axhline(p.porosity, color=MUTED, ls=":", lw=1)
    cx.axvspan(0.5 * L, 1.5 * L, color=BLUE, alpha=0.1, lw=0)
    inner = slab_porosity(c, d, L, 0.5 * L, 1.5 * L)
    cx.set(xlabel="distance along the flow (pellet diameters)", ylabel="porosity of the cross-section", ylim=(0, 1.02))
    cx.set_title(f"Between the planes: {inner:.3f} (target {a.porosity:g})", fontsize=10)
    cx.grid(alpha=0.25)
    for side in ("top", "right"):
        cx.spines[side].set_visible(False)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "packing.png"), dpi=150)


if __name__ == "__main__":
    main()
