"""Additional-clock test of the fixed zonal electric field reconstruction at the limiter."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.limiter import drop, run
from gyrofluid.spatial import cases

KINDS = ("executed", "periodic_load", "periodic_metric", "periodic_both")


def cells(planes, z):
    w = 0.5 * (1 + np.array([-1, 1]) / np.sqrt(3))
    col = (1 - w) * planes[12:-1, None, :].transpose(0, 2, 1) + w * planes[13:, None, :].transpose(
        0, 2, 1
    )
    wall = col[:, 0 if not z else -1]
    near = col[:, 1 if not z else -2]
    return np.stack(((wall - near) / np.sqrt(3), wall))


def reference(dg, z):
    # At fixed x Gauss point ±1, take the z-odd part for the drop
    # and evaluate the boundary at ±√3; all y-odd terms integrate out.
    p = 100 * dg[8, 12:, :, z, :].mean(axis=1)
    sign = -1 if z == 0 else 1
    x = np.array([-1, 1])
    even = p[:, 0, None] + p[:, 1, None] * x
    odd = sign * (p[:, 3, None] + p[:, 5, None] * x)
    return np.stack((2 * odd, even + np.sqrt(3) * odd))


def errors(a, b):
    if a.shape != b.shape or not np.isfinite(b).all() or not np.isfinite(a).all():
        raise ValueError("voltage alignment")
    ref = np.linalg.norm(b)
    return {
        "points": a.size,
        "reference_rms_V": float(np.sqrt(np.mean(b**2))),
        "error_rms_V": float(np.sqrt(np.mean((a - b) ** 2))),
        "relative_l2": float(np.linalg.norm(a - b) / ref) if ref else None,
        "wrong_sign": int(np.sum(a * b < 0)),
    }


def measure(root, dest):
    inputs.guard(root, dest, Path(__file__).parent)
    scores = []
    events = []
    sums = defaultdict(list)
    for sid, ny in run.GRIDS:
        inputs.guard(root, dest)
        g, snaps = cases.load(root, sid, ny)
        for tag, (clock, dg) in snaps.items():
            subset = (
                "cold" if tag == 0 else ("start" if tag in run.frames(sid, ny) else "additional")
            )
            phi = {k: drop.planes(g, dg[1] - dg[0], k) for k in KINDS}
            for z in [0, 15]:
                target = reference(dg, z)
                for k, v in phi.items():
                    a = cells(v, z)
                    for i in [0, 1]:
                        events.append(
                            {
                                "run": sid,
                                "ny": ny,
                                "frame": tag,
                                "time_us": 1e6 * clock,
                                "subset": subset,
                                "z": z,
                                "bx": i,
                                "geometry": k,
                                "drop_V": a[0, 0, i],
                                "reference_drop_V": target[0, 0, i],
                                "face_V": a[1, 0, i],
                                "reference_face_V": target[1, 0, i],
                            }
                        )
                    for region, sl in [("first", slice(1)), ("rest", slice(1, None))]:
                        for j, variable in enumerate(("drop", "face")):
                            sums[(sid, ny, subset, region, z, k, variable)].append(
                                (a[j, sl], target[j, sl])
                            )
    for key, values in sums.items():
        a, b = map(np.stack, zip(*values, strict=True))
        scores.append(
            dict(
                zip(
                    ("run", "ny", "subset", "region", "z", "geometry", "variable"), key, strict=True
                )
            )
            | errors(a, b)
        )
    assert len(events) == 36 * 2 * 2 * 4 and len(scores) == 4 * 3 * 2 * 2 * 4 * 2
    response.output(dest, {"voltage": events, "by_group": scores})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    measure(a.root, a.dest)
