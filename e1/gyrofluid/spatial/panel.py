"""Frozen spatial DG roster. The worker receives only geometry, initial state and durations."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs
from gyrofluid.spatial import cases, run


def contrast(dg):
    """Remove only zonal, nonconstant subcell coefficients, preserving charge."""
    y = dg.copy()
    high = y[:8, ..., 1:]
    zone = high.mean(axis=2, keepdims=True)
    zone[:2] = zone[:2].mean(axis=0)
    high -= zone
    np.testing.assert_array_equal(y[..., 0], dg[..., 0])
    np.testing.assert_allclose(y[1] - y[0], dg[1] - dg[0], atol=2.0e-15, rtol=0)
    residue = y[:8] - dg[:8]
    if np.max(np.ptp(residue, axis=2)) > 2.0e-14:
        raise ValueError("altered non-zonal component")
    return y


def origins(root):
    for sid, ny in run.GRIDS:
        inputs.guard(root, Path(__file__).parent)
        g, snaps = cases.load(root, sid, ny)
        for tag in run.frames(sid, ny):
            a, x = snaps[tag]
            b, y = snaps[tag + 1]
            for arm in run.arms(tag):
                init = contrast(x) if arm == "contrast" else x
                flags = cases.check(init)
                if bool(flags["mean"] + flags["gauss"]) != run.reject(sid, arm):
                    raise ValueError("admission changed")
                if arm != "native" and any(flags.values()):
                    raise ValueError("trace changed")
                yield (sid, ny, tag, arm), (g, a, b, init, y, flags)


def prepare(root):
    files = {}
    jobs = []
    for key, (g, a, b, init, _, _) in origins(root):
        if run.reject(key[0], key[3]):
            continue
        files["input/" + run.stem(key) + ".bin"] = cases.packet(g, init)
        jobs.extend([*key, order, steps, b - a] for order in (4, 6) for steps in run.steps(key[2]))
    run.roster(jobs)
    files["input/jobs.json"] = json.dumps(jobs, separators=(",", ":")).encode()
    return files
