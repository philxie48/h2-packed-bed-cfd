"""The gas flow in three beds of the batch -> figures/batch_flow.png and figures/flow.gif

    python scripts/plot_batch_flow.py --gpu

The batch keeps numbers only, so the beds are solved again here (same packing, grid and gas speed; the friction is compared
with the stored value). The flow fields stay in results/batchflow_*.npz, so a second call only redraws.

Dense and open: the beds near the two ends of the porosity range that lie closest to the mean Ergun line. Gap: the bed with
the widest straight gap through the box, moved so that the gap is in view. All three have the same superficial gas speed.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
from matplotlib.patches import Circle                               # noqa: E402
from PIL import Image, ImageDraw, ImageFont                         # noqa: E402
from scipy.ndimage import map_coordinates                           # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bedflow.bed_flow import solve_bed                              # noqa: E402
from bedflow.packing import Packing, random_packing                 # noqa: E402

PELLET, EDGE, MUTED, NIGHT = "#d9d4cf", "#8a817a", "#6b7280", (16, 20, 28)
L, RUN, TOP = 4.0, 2, 8.0                                           # box, index of the gas speed (Re ~30), end of the colour scale


def stored():
    rows = []
    for path in glob.glob(os.path.join(ROOT, "results", "batch_*of*.jsonl")):
        with open(path) as fh:
            rows += [r for r in map(json.loads, fh) if "same_as" not in r]
    return sorted(rows, key=lambda r: r["id"])


def packing(r):
    return random_packing(r["porosity"], L, size_cv=r["size_cv"], seed=r["seed"])


def clearance(p, n=160):
    """Distance to the nearest pellet for every line of sight along the flow, on an x-y grid."""
    xy = (np.arange(n) + 0.5) * p.L / n
    at = np.stack(np.meshgrid(xy, xy, indexing="ij"), -1)
    free = np.full((n, n), np.inf)
    for c, d in zip(p.centres, p.diameters):
        v = at - c[:2]
        v -= p.L * np.round(v / p.L)
        free = np.minimum(free, np.hypot(v[..., 0], v[..., 1]) - d / 2)
    i = np.unravel_index(free.argmax(), free.shape)
    return free.max(), at[i]


def choose(rows):
    drop = np.array([r["runs"][RUN]["friction"] / (171 + 1.59 * r["runs"][RUN]["Re"] / (1 - r["porosity"])) - 1 for r in rows])
    e, gap = np.array([r["porosity"] for r in rows]), np.array([clearance(packing(r))[0] for r in rows])
    cost = lambda far: abs(drop) + 10 * np.maximum(far - 0.008, 0) + 10 * (gap > 0.03)
    return dict(dense=rows[int(np.argmin(cost(e - 0.40)))], open=rows[int(np.argmin(cost(0.50 - e)))], gap=rows[int(np.argmax(gap))])


def field(r, gpu):
    """Cell-centred velocity / superficial speed, and the packing."""
    p, path = packing(r), os.path.join(ROOT, "results", f"batchflow_{r['id']}.npz")
    if not os.path.exists(path):
        q, f = solve_bed(p, r["runs"][RUN]["target"], r["cells_per_d"], gpu=gpu)
        u = np.stack([0.5 * (f.velocity(b) + np.roll(f.velocity(b), -1, b)) for b in range(3)]) / q["Re"]
        np.savez_compressed(path, u=u.astype(np.float32), friction=q["friction"] * r["d32"] ** 2)
    with np.load(path) as m:
        u, fr = m["u"], float(m["friction"])
    was = r["runs"][RUN]["friction"]
    print(f"bed {r['id']}: porosity {r['porosity']:.3f}, friction {fr:.2f}, in the batch {was:.2f}")
    if abs(fr / was - 1) > 1e-3:
        print("   not the same packing as in the batch")
    return p, u


def moved(p, u, to):
    """The same periodic bed, shifted by whole cells."""
    n = u.shape[1]
    s = np.round(np.array(to) * n / L).astype(int)
    return Packing((p.centres + s * L / n) % L, p.diameters, L, p.info), np.roll(u, s, (1, 2, 3))


# ---- a small renderer: spheres with a depth buffer, so pellets hide the gas behind them
class View:
    """Looks across the bed; the gas runs from left to right. Axes: x up, y away from the viewer, z along the flow."""

    def __init__(self, size):
        w = np.array([-0.34, 1.0, 0.30])
        self.w = w / np.linalg.norm(w)
        r = np.array([0, 0, 1.0]) - self.w[2] * self.w
        self.r = r / np.linalg.norm(r)
        self.up = np.cross(self.w, self.r)
        self.up *= np.sign(self.up[0])
        self.size, self.mid = size, np.full(3, L / 2)
        self.scale = size / (1.62 * L)

    def to(self, x):
        v = x - self.mid
        return self.size / 2 + self.scale * (v @ self.r), self.size / 2 - self.scale * (v @ self.up), v @ self.w

    def spheres(self, centres, diameters):
        n = self.size
        rgb, z = np.empty((n, n, 3)), np.full((n, n), np.inf)
        rgb[:] = NIGHT
        light = np.array([0.45, 0.78, -0.43])                       # right, up, away: from the upper front
        light /= np.linalg.norm(light)
        for c, d in zip(centres, diameters):
            cx, cy, cz = self.to(c)
            R = d / 2 * self.scale
            i = np.arange(max(0, int(cy - R)), min(n, int(cy + R) + 2))
            j = np.arange(max(0, int(cx - R)), min(n, int(cx + R) + 2))
            a, b = (j[None, :] + 0.5 - cx) / R, (cy - i[:, None] - 0.5) / R
            k = 1.0 - a * a - b * b
            t = np.sqrt(np.maximum(k, 0.0))
            depth = cz - d / 2 * t
            box = np.ix_(i, j)
            hit = (k > 0) & (depth < z[box])
            shade = 0.30 + 0.70 * np.maximum(a * light[0] + b * light[1] - t * light[2], 0.0)
            fog = np.clip(1.05 - 0.16 * (depth + 1.0), 0.45, 1.0)   # further away, darker
            col = np.array([196, 142, 108]) * (shade * fog)[..., None]
            rgb[box] = np.where(hit[..., None], col, rgb[box])
            z[box] = np.where(hit, depth, z[box])
        return rgb, z

    def dots(self, rgb, z, x, colour, alpha, radius):
        """Paint points that are not behind a pellet."""
        px, py, pz = self.to(x)
        i, j = py.astype(int), px.astype(int)
        ok = (i >= radius) & (i < self.size - radius) & (j >= radius) & (j < self.size - radius)
        i, j, pz, colour, alpha = i[ok], j[ok], pz[ok], colour[ok], alpha[ok]
        for a in range(-radius, radius + 1):
            for b in range(-radius, radius + 1):
                if a * a + b * b <= radius * radius + 0.5:
                    see = pz < z[i + a, j + b]
                    t = alpha[see, None]
                    rgb[(i + a)[see], (j + b)[see]] = (1 - t) * rgb[(i + a)[see], (j + b)[see]] + t * colour[see]

    def frame(self, rgb, z):
        """Edges of the box, hidden behind pellets like everything else."""
        t = np.linspace(0, L, 1200)
        for b in range(3):
            for p in (0, L):
                for q in (0, L):
                    x = np.full((len(t), 3), 0.0)
                    x[:, b], x[:, (b + 1) % 3], x[:, (b + 2) % 3] = t, p, q
                    self.dots(rgb, z, x, np.full((len(t), 3), 120.0), np.full(len(t), 0.5), 1)


def paths(u, seeds, time, keep):
    """Follow the gas (midpoint rule, fixed step in time). Time unit: pellet diameter / superficial speed."""
    n = u.shape[1]
    at = lambda x: np.stack([map_coordinates(u[b], x.T * n / L - 0.5, order=1, mode="grid-wrap") for b in range(3)], 1)
    dt = 0.35 * L / n / float(np.linalg.norm(u, axis=0).max())
    every = max(1, int(round(time / keep / dt)))
    dt = time / keep / every
    x, out, speed = seeds.copy(), [], []
    for m in range(keep * every):
        v = at(x)
        if m % every == 0:
            out.append(x.copy())
            speed.append(np.linalg.norm(v, axis=1))
        x = x + dt * at(x + 0.5 * dt * v)
    return np.array(out), np.array(speed)


def entering(u, count, rng, y_from):
    """Points on the inlet plane, more where more gas enters."""
    n = u.shape[1]
    w = np.maximum(u[2, :, :, 0], 0.0).astype(float)
    w[:, :int(y_from / L * n)] = 0.0
    i = rng.choice(w.size, count, p=w.ravel() / w.sum())
    return np.c_[(np.stack(np.unravel_index(i, w.shape), 1) + rng.random((count, 2))) * L / n, np.full(count, 0.5 * L / n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    rows, cmap = stored(), plt.get_cmap("viridis")
    beds = []
    drop = lambda r: r["runs"][RUN]
    at30 = lambda r: np.interp(30.0, [q["Re"] for q in r["runs"]], [q["friction"] * q["Re"] for q in r["runs"]]) \
        * (1 - r["porosity"]) ** 2 / r["porosity"] ** 3
    picked = choose(rows)
    for name, r in picked.items():
        p, u = field(r, a.gpu)
        cut = L / 2
        if name == "gap":
            size, where = clearance(p)
            p, u = moved(p, u, (L / 2 - where[0], 0.42 * L - where[1], 0.0))
            cut = 0.42 * L
        beds.append(dict(name=name, r=r, p=p, u=u, cut=cut, rel=at30(r) / at30(picked["open"])))
        if name == "gap":
            print(f"   straight gap with a radius of {size:.2f} pellet diameters")
    text = dict(dense="Dense bed", open="Open bed", gap="Straight gap")
    S, view = 1000, View(1000)
    scene = []
    for b in beds:
        back = b["p"].centres[:, 1] > 0.44 * L                      # the front pellets are left out to see the gas
        c, d = b["p"].centres[back], b["p"].diameters[back]
        scene.append(view.spheres(c, d))

    # ---- still picture: gas paths and a cut
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED})
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.6), gridspec_kw=dict(hspace=0.10, wspace=0.10, height_ratios=[1.04, 1]))
    for k, b in enumerate(beds):
        rgb, z = scene[k][0].copy(), scene[k][1]
        view.frame(rgb, z)
        x, s = paths(b["u"], entering(b["u"], 260, np.random.default_rng(0), 0.2 * L), 4.0, 2600)
        ok = x[..., 2] < L
        ok &= np.cumsum(~ok, 0) == 0
        view.dots(rgb, z, x[ok], 255 * cmap(np.clip(s[ok] / TOP, 0, 1))[:, :3], np.full(ok.sum(), 0.75), 1)
        ax = axes[0, k]
        ax.imshow(np.clip(rgb, 0, 255).astype(np.uint8), interpolation="lanczos")
        ax.set(xlim=(60, S - 60), ylim=(S - 110, 0))
        ax.set_axis_off()
        ax.set_title(f"{text[b['name']]}, porosity {b['r']['porosity']:.2f}", loc="left", fontweight="bold", fontsize=11)
        ax = axes[1, k]
        n = b["u"].shape[1]
        j = min(n - 1, int(b["cut"] / L * n))
        yj = (j + 0.5) * L / n
        im = ax.imshow(np.linalg.norm(b["u"][:, :, j], axis=0), origin="lower", extent=(0, L, 0, L), cmap="viridis", vmin=0, vmax=TOP)
        for c, d in zip(b["p"].centres, b["p"].diameters):
            o = (c[1] - yj + L / 2) % L - L / 2
            if abs(o) < d / 2:
                for sx in (-L, 0, L):
                    for sz in (-L, 0, L):
                        ax.add_patch(Circle((c[2] + sz, c[0] + sx), np.sqrt(d * d / 4 - o * o), fc=PELLET, ec=EDGE, lw=0.6))
        i = np.arange(2, n, 5)
        free = np.linalg.norm(b["u"][:, :, j], axis=0)[np.ix_(i, i)] > 0.15
        X, Z = np.meshgrid((i + 0.5) * L / n, (i + 0.5) * L / n, indexing="ij")
        ax.quiver(Z[free], X[free], b["u"][2][:, j][np.ix_(i, i)][free], b["u"][0][:, j][np.ix_(i, i)][free], color="white", scale=75,
                  width=0.0026)
        ax.set(xlim=(0, L), ylim=(0, L), xlabel="along the flow (pellet diameters)", ylabel="across (pellet diameters)" if k == 0 else "",
               xticks=range(5), yticks=range(5))
        ax.set_title(f"pressure drop {b['rel']:.1f} x the open bed" if b["name"] != "open" else "pressure drop 1 (reference)",
                     loc="left", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.55, pad=0.015, label="gas speed / superficial speed")
    fig.savefig(os.path.join(ROOT, "figures", "batch_flow.png"), dpi=140, bbox_inches="tight")

    # ---- moving picture: every tracer enters, crosses the bed and starts again, so the loop has no seam
    frames, time, tail, out, count = 64, 3.2, 7, [], 1100
    sub = 6                                                         # trail points per frame
    tracks = [paths(b["u"], entering(b["u"], count, np.random.default_rng(1), 0.2 * L), time, frames * sub) for b in beds]
    phase = np.random.default_rng(2).integers(0, frames * sub, count)
    try:
        font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    small = 400
    dim = [np.array(NIGHT) + (q[0] - np.array(NIGHT)) * 0.62 for q in scene]        # darker pellets, so the gas stands out
    for m in range(frames):
        tiles = []
        for k, b in enumerate(beds):
            rgb, z = dim[k].copy(), scene[k][1]
            view.frame(rgb, z)
            x, s = tracks[k]
            for g in range(tail * sub, -1, -1):
                i = (m * sub + phase) % (frames * sub) - g
                on = (i >= 0)
                q = np.flatnonzero(on)
                pos = x[i[q], q]
                q_in = pos[:, 2] < L
                q, pos = q[q_in], pos[q_in]
                col = 255 * cmap(0.25 + 0.75 * np.clip(s[i[q], q] / TOP, 0, 1))[:, :3]
                view.dots(rgb, z, pos, col, np.full(len(q), 1.0 if g == 0 else 0.7 * (1 - g / (tail * sub + 1))), 5 if g == 0 else 2)
            t = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((small, small), Image.LANCZOS)
            tiles.append(t)
        sheet = Image.new("RGB", (3 * small, small + 30), NIGHT)
        pen = ImageDraw.Draw(sheet)
        for k, (b, t) in enumerate(zip(beds, tiles)):
            sheet.paste(t, (k * small, 30))
            pen.text((k * small + 14, 10), f"{text[b['name']]}, porosity {b['r']['porosity']:.2f}", fill=(235, 238, 242), font=font)
        out.append(sheet)
    # palette: the picture plus a strip of the colour scale, otherwise the few bright pixels lose their colour
    both = Image.new("RGB", (out[0].width, out[0].height + 260), NIGHT)
    both.paste(out[0], (0, 0))
    ramp = np.repeat((255 * cmap(np.linspace(0.25, 1, out[0].width))[:, :3]).astype(np.uint8)[None], 260, 0)
    both.paste(Image.fromarray(ramp), (0, out[0].height))
    pal = both.quantize(160, method=Image.MEDIANCUT)
    out = [f.quantize(palette=pal, dither=Image.NONE) for f in out]
    path = os.path.join(ROOT, "figures", "flow.gif")
    out[0].save(path, save_all=True, append_images=out[1:], duration=80, loop=0, optimize=False)
    print(f"flow.gif: {os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
