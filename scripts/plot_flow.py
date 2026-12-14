"""Solve one bed and picture the flow -> figures/flow.png

    python scripts/plot_flow.py --gpu [--re 20] [--porosity 0.42] [--seed 1] [--cells-per-d 32]

The solved field is kept in results/flow_*.npz, so a second call only redraws.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.colors import LightSource                           # noqa: E402
from matplotlib.patches import Circle                               # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection             # noqa: E402
from scipy.ndimage import map_coordinates                           # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bedflow.bed_flow import solve_bed                              # noqa: E402
from bedflow.packing import random_packing                          # noqa: E402

PELLET, EDGE, INK, MUTED = "#d9d4cf", "#8a817a", "#1f2328", "#6b7280"


def solve(a):
    """Cell-centred velocity (gas speed / superficial speed) and pressure (along the mean gradient too)."""
    path = os.path.join(ROOT, "results", f"flow_e{a.porosity:g}_s{a.seed}_Re{a.re:g}_c{a.cells_per_d}.npz")
    p = random_packing(a.porosity, a.L, seed=a.seed)
    if not os.path.exists(path):
        r, f = solve_bed(p, a.re, a.cells_per_d, gpu=a.gpu)
        print({k: v for k, v in r.items() if k != "u_side"})
        u = np.stack([0.5 * (f.velocity(b) + np.roll(f.velocity(b), -1, b)) for b in range(3)]) / r["Re"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, u=u.astype(np.float32), p=f.field(f.p).astype(np.float32), G=r["G"], Re=r["Re"],
                            steady=r["steady"])
    with np.load(path) as m:
        return p, {k: m[k] for k in m.files}


def solid_mask(p, n):
    """True in the cells whose centre lies in a pellet."""
    h = p.L / n
    x = (np.arange(n) + 0.5) * h
    out = np.zeros((n, n, n), bool)
    for c, d in zip(p.centres, p.diameters):
        r2 = [((x - c[b] + p.L / 2) % p.L - p.L / 2) ** 2 for b in range(3)]
        out |= r2[0][:, None, None] + r2[1][None, :, None] + r2[2][None, None, :] < d * d / 4
    return out


def streamlines(u, L, seeds, length):
    """Midpoint integration with a fixed step in distance; the positions are not wrapped."""
    n = u.shape[1]

    def at(x):
        return np.stack([map_coordinates(u[b], x.T * n / L - 0.5, order=1, mode="grid-wrap") for b in range(3)], 1)

    ds, x, path, speed = 0.4 * L / n, seeds.copy(), [seeds.copy()], []
    for _ in range(int(length / ds)):
        v = at(x)
        v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]
        w = at(x + 0.5 * ds * v)
        s = np.linalg.norm(w, axis=1)
        x = x + ds * w / np.maximum(s, 1e-9)[:, None]
        path.append(x.copy())
        speed.append(s)
    return np.array(path), np.array(speed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--re", type=float, default=20.0)
    ap.add_argument("--porosity", type=float, default=0.42)
    ap.add_argument("--L", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cells-per-d", type=int, default=32)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    p, m = solve(a)
    u, L, n = m["u"], p.L, m["u"].shape[1]
    h, speed, solid = L / n, np.linalg.norm(u, axis=0), solid_mask(p, n)
    z = (np.arange(n) + 0.5) * h
    top = float(np.percentile(speed[~solid], 99.5))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED})
    fig = plt.figure(figsize=(13, 9.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.24, wspace=0.12)

    # 3D: pellets and streamlines
    ax = fig.add_subplot(gs[0, 0], projection="3d", computed_zorder=False)
    s, t = np.mgrid[0:np.pi:31j, 0:2 * np.pi:61j]
    ball = np.sin(s) * np.cos(t), np.sin(s) * np.sin(t), np.cos(s)
    light = LightSource(azdeg=300, altdeg=50)
    back = (p.centres[:, 1] > 0.5 * L)                      # the back half of the bed, so the gas stays visible
    for c, d in zip(p.centres[back], p.diameters[back]):
        ax.plot_surface(*(d / 2 * b + c[q] for b, q in zip(ball, (2, 1, 0))), color="#c98f6b", lw=0, rstride=1, cstride=1,
                        antialiased=False, shade=True,
                        lightsource=light, zorder=1)
    rng = np.random.default_rng(0)
    g = rng.uniform(0, L, (900, 2))
    seeds = np.c_[g[:, 0], 0.5 * g[:, 1], np.full(len(g), 0.5 * h)]
    i = np.minimum((seeds / h).astype(int), n - 1)
    seeds = seeds[speed[i[:, 0], i[:, 1], i[:, 2]] > 0.3][:150]
    x, v = streamlines(u, L, seeds, 1.6 * L)
    for q in range(x.shape[1]):
        keep = (x[1:, q, 2] < L) & (x[1:, q, 2] > 0)
        pts = x[:, q][:, [2, 1, 0]]
        seg = np.stack([pts[:-1], pts[1:]], 1)[keep]
        lc = Line3DCollection(seg, cmap="viridis", lw=0.9, zorder=3)
        lc.set_array(v[keep, q])
        lc.set_clim(0, top)
        ax.add_collection3d(lc)
    ax.set(xlim=(0, L), ylim=(0, L), zlim=(0, L))
    ax.set_box_aspect((1, 1, 1), zoom=1.12)
    ax.view_init(18, -68)
    ax.set_axis_off()
    ax.set_title("Gas paths (front half of the pellets hidden)", loc="left", fontweight="bold", fontsize=10)

    # cuts
    j = n // 2
    cut = np.ma.masked_where(solid[:, j], speed[:, j])
    k = np.arange(n) * h + h / 2
    # total pressure drop: the periodic part plus the mean gradient, in units of G d
    pr = np.ma.masked_where(solid[:, j], m["p"][:, j] / float(m["G"]) - k[None, :])
    pr = pr - pr.mean()
    for spec, f, cmap, lim, label, title in (
            (gs[0, 1], cut, "viridis", (0, top), "gas speed / superficial speed", "Gas speed in a cut through the bed"),
            (gs[1, 0], pr, "cividis", (float(pr.min()), float(pr.max())), "pressure / (mean gradient x diameter)",
             "Pressure in the same cut")):
        bx = fig.add_subplot(spec)
        im = bx.imshow(f, origin="lower", extent=(0, L, 0, L), cmap=plt.get_cmap(cmap).with_extremes(bad=PELLET), vmin=lim[0], vmax=lim[1], interpolation="nearest")
        yj = (j + 0.5) * h
        for c, d in zip(p.centres, p.diameters):
            for sx in (-L, 0, L):
                for sy in (-L, 0, L):
                    for sz in (-L, 0, L):
                        o = abs(c[1] + sy - yj)
                        if o < d / 2:
                            bx.add_patch(Circle((c[2] + sz, c[0] + sx), np.sqrt(d * d / 4 - o * o), fc=PELLET, ec=EDGE, lw=0.6))
        if cmap == "viridis":
            e = 6
            ii = np.arange(e // 2, n, e)
            X, Z = np.meshgrid(k[ii], k[ii], indexing="ij")
            ok = ~solid[ii][:, j][:, ii]
            bx.quiver(Z[ok], X[ok], u[2][ii][:, j][:, ii][ok], u[0][ii][:, j][:, ii][ok], color="white", scale=75, width=0.0022)
        bx.set(xlim=(0, L), ylim=(0, L), xlabel="along the flow (pellet diameters)", ylabel="across (pellet diameters)")
        bx.set_title(title, loc="left", fontweight="bold", fontsize=10)
        fig.colorbar(im, ax=bx, shrink=0.9, pad=0.02, label=label)

    # distribution of the axial speed
    cx = fig.add_subplot(gs[1, 1])
    w = u[2][~solid]
    cx.hist(w, bins=np.linspace(-1.5, 12, 109), density=True, color="#2a78d6")
    cx.axvline(0, color=INK, lw=0.8)
    cx.axvline(w.mean(), color="#eb6834", lw=1.6)
    cx.text(w.mean() + 0.15, 0.93, f"mean {w.mean():.1f}", color=INK, transform=cx.get_xaxis_transform())
    share = 100 * (w < 0).mean()
    fast = np.sort(w)[::-1]
    half = 100 * np.searchsorted(np.cumsum(fast), 0.5 * w.sum()) / w.size
    cx.text(0.97, 0.6, f"{share:.0f} % of the gas space flows backwards\n\n"
            f"the fastest {half:.0f} % of the gas space\ncarries half of the flow", transform=cx.transAxes, ha="right", color=INK)
    cx.set(xlabel="gas speed along the flow / superficial speed", ylabel="share of the gas space (per unit speed)", xlim=(-1.5, 12))
    cx.set_title("How uneven the flow is", loc="left", fontweight="bold", fontsize=10)
    for side in ("top", "right"):
        cx.spines[side].set_visible(False)
    print(f"Re {float(m['Re']):.1f}  steady {bool(m['steady'])}  backwards {share:.1f} %  half the flow in {half:.1f} %  "
          f"max speed {speed.max():.1f}")
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "flow.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
