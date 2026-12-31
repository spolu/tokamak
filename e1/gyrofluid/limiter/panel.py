"""Frozen limiter origins. Only the chart, initial state and durations leave the host."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs
from gyrofluid.limiter import run
from gyrofluid.spatial import cases, edge, panel


def initial(x, arm):
    if arm in ("cold", "native"):
        return x
    if arm == "ends":
        u = x.copy()
        for z in (0, 15):
            u[4:8, 12:, :, z, :] *= [1, 1, 1, 0, 1, 0, 0, 0]
    else:
        u = panel.contrast(x)
        if arm == "radial":
            u[:2, :2, ..., 1] = x[:2, :2, ..., 1]
        elif arm == "rule":
            u[:2, ..., 1] += edge.edge(x[:2, ..., 0].mean(axis=(0, 2)))[:, None, :]
        elif arm != "flat":
            raise ValueError("unknown limiter arm")
    np.testing.assert_array_equal(u[..., 0], x[..., 0])
    np.testing.assert_allclose(u[1] - u[0], x[1] - x[0], atol=2.0e-15, rtol=0)
    return u


def origins(root):
    for sid, ny in run.GRIDS:
        inputs.guard(root, Path(__file__).parent)
        g, snaps = cases.load(root, sid, ny)
        for tag in run.frames(sid, ny):
            a, x = snaps[tag]
            b, y = snaps[tag + 1]
            for arm in run.arms(tag):
                inputs.guard(root, Path(__file__).parent)
                init = initial(x, arm)
                flags = cases.check(init)
                # Only the two unchanged NT native origins have bad Gauss points.
                if flags["mean"] or flags["gauss"] != (4 * ny if run.reject(sid, arm) else 0):
                    raise ValueError("admission changed")
                if arm not in ("native", "ends") and any(flags.values()):
                    raise ValueError("trace changed")
                yield (sid, ny, tag, arm), (g, a, b, init, y, flags)


def prepare(root):
    files = {}
    jobs = []
    for key, (g, a, b, init, _, _) in origins(root):
        sid, _, tag, arm = key
        if run.reject(sid, arm):
            continue
        files["input/" + run.stem(key) + ".bin"] = cases.packet(g, init)
        jobs.extend(
            [*key[:3], variant, order, steps, b - a]
            for variant in run.schemes(sid, arm)
            for order in run.orders(variant)
            for steps in run.steps(tag)
        )
    run.roster(jobs)
    files["input/jobs.json"] = json.dumps(jobs, separators=(",", ":")).encode()
    return files
