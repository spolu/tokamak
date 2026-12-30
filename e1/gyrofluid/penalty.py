"""Initial projection of the fluid Rusanov jump alone onto an injected density wave."""

import argparse
from pathlib import Path

import numpy as np

from . import drive, inputs, response, start


def factor(ny, k):
    """Recover the exact jump for a minmod-limited cosine, not a pure first-order mode."""
    if k <= 0 or 2 * k >= ny:
        raise ValueError("unresolved cosine")
    wave = 2 * np.pi * k / ny
    c = np.cos(wave * (np.arange(ny) + 0.5))
    d = np.roll(c, -1) - c
    l = np.roll(d, 1)
    slope = np.where(l * d > 0, np.sign(d) * np.minimum(abs(d), abs(l)), 0.0)
    jump = d - 0.5 * (slope + np.roll(slope, -1))
    return 0.5 * (d @ jump) / (c @ c)


def rates(g, q, ny, k):
    n, m, h, p = q.mean(axis=3).transpose(1, 0, 2, 3)
    v = m / n
    t = 2 * (h - p) / n - v * v
    speed = (
        np.abs(g[7]) * (v * v + 6 * t + 4 * np.abs(v) * np.sqrt(t)) + np.abs(g[10]) * 3.5 * p / n
    )
    phys = start.CS * speed / g[0]
    x = start.STEP[0] * (0.5 + np.arange(start.GRID[0]))
    weight = (n * np.exp(-0.5 * (x[:, None] / 0.0036) ** 2)) ** 2
    eff = (phys * weight).sum(axis=(1, 2)) / weight.sum(axis=(1, 2))
    dy = start.STEP[1] * start.GRID[1] / ny
    return factor(ny, k) * eff / dy * 1.0e-6


def run(root, out):
    inputs.guard(root, out)
    rows = []
    for sid in drive.PILOTS:
        g, q = start.case_input(root, sid)
        for ny in drive.GRIDS:
            for k in drive.MODES:
                a = 2 * np.pi * k / ny
                d = rates(g, q, ny, k)
                rows.append(
                    {
                        "run": sid,
                        "ny": ny,
                        "k": k,
                        "derivative": np.sin(a) / a,
                        "laplacian": (np.sin(a / 2) / (a / 2)) ** 2,
                        "jump_factor": factor(ny, k),
                        "e_decay_per_us": d[0],
                        "i_decay_per_us": d[1],
                    }
                )
    response.output(out, {"penalty": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
