"""Time every operator of the solver on the CPU and on the GPU -> results/benchmark.json

    python scripts/benchmark_gpu.py [--L 4] [--cells-per-d 24]

Run it on an idle machine. Both sides use double precision and the same pellet bed.
"""
import argparse
import json
import os
import sys
import time

import cupy as cp
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from bedflow.bed_flow import make_flow                              # noqa: E402
from bedflow.packing import random_packing                          # noqa: E402
from bedflow.transport import Vapour                                # noqa: E402


def clock(f, gpu, repeat=30):
    """Best of five averages [ms]; waits for the GPU, which otherwise runs on behind our back."""
    def wait():
        if gpu:
            cp.cuda.get_current_stream().synchronize()
    f()
    best = np.inf
    for _ in range(5):
        wait()
        t = time.perf_counter()
        for _ in range(repeat):
            f()
        wait()
        best = min(best, (time.perf_counter() - t) / repeat)
    return 1e3 * best


def measure(p, a, gpu):
    f = make_flow(p, 20.0, a.cells_per_d, gpu)
    for _ in range(30):
        f.step()
    it, s0 = f.cg_iters, f.steps
    out = dict(step=clock(f.step, gpu, 10))
    out["cg_per_step"] = (f.cg_iters - it) / (f.steps - s0)
    k, n, h, dt = f.k, f.n, f.h, f.time_step()
    k.use_threads(f.div.size)
    U, p0, zero = f.U.copy(), f.p.copy(), k.xp.zeros_like(f.phi)
    q, r = f.p.copy(), f.p.copy()
    out["predict"] = clock(lambda: k.predict(f.U, f.Uo, f.C, f.Co, f.p, f.opn, f.X, f.S, f.g, f.nu, h, dt, 1.5, -0.5, *n), gpu)
    out["divergence"] = clock(lambda: k.divergence(f.U, f.div, h, *n), gpu)
    out["apply + dot"] = clock(lambda: k.apply(q, f.Aq, f.opn, *n), gpu)
    out["cg_update + dot"] = clock(lambda: k.cg_update(zero, r, q, f.Aq, f.minv, 0.0, *n), gpu)
    out["cg_direction"] = clock(lambda: k.cg_direction(q, r, f.minv, 0.5), gpu)
    out["correct + max"] = clock(lambda: k.correct(U, p0, zero, f.opn, dt, h, *n), gpu)
    out["wrap"] = clock(lambda: k.wrap(f.p, *n), gpu)
    v = Vapour(f, p.centres, p.diameters, 1.08)
    out["carry"] = clock(v.step, gpu)
    out["release (always CPU)"] = clock(v.release, gpu, 5)
    # plain copy with scaling: what the memory can deliver
    x, y = k.xp.ones(20_000_000), k.xp.ones(20_000_000)
    if gpu:
        triad = cp.ElementwiseKernel("float64 x", "float64 y", "y = y + 0.5 * x", "triad")
        t = clock(lambda: triad(x, y), True, 10)
    else:
        t = clock(lambda: k.cg_direction(y, x, x, 0.5), False, 10)  # same traffic plus nothing new: m and r are one array
    out["memory GB/s"] = 3 * 8 * x.size / (t * 1e-3) / 1e9
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--L", type=float, default=4.0)
    ap.add_argument("--cells-per-d", type=int, default=24)
    a = ap.parse_args()
    p = random_packing(0.42, a.L, seed=1)
    cpu, gpu = measure(p, a, False), measure(p, a, True)
    dev = cp.cuda.Device()
    info = {q: dev.attributes[q] for q in ("MultiProcessorCount", "ClockRate", "GlobalMemoryBusWidth", "MemoryClockRate",
                                           "SingleToDoublePrecisionPerfRatio")}
    info["name"] = cp.cuda.runtime.getDeviceProperties(dev.id)["name"].decode()
    print(info, "cells per side", round(a.L * a.cells_per_d))
    for q in cpu:
        ratio = gpu[q] / cpu[q] if "GB" in q else cpu[q] / gpu[q]
        print(f"{q:22s} CPU {cpu[q]:8.3f}   GPU {gpu[q]:8.3f}   {ratio:6.1f} x")
    with open(os.path.join(ROOT, "results", "benchmark.json"), "w") as fh:
        json.dump(dict(side=round(a.L * a.cells_per_d), device=info, cpu=cpu, gpu=gpu), fh, indent=1)


if __name__ == "__main__":
    main()
