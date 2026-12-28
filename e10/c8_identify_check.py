"""Independent phase-difference test using explicit positive density modes and polar angles."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import c8_drift_fit as fit
from . import c8_identify as i
from . import c8_identify_report as report
from . import c8_phase as ph
from . import c8_scan_inputs as src
from .c8 import require


def direct(z):
    n = np.arange(24)
    a = 2 * np.pi * np.outer(n, np.arange(1, 6)) / 24
    return z.swapaxes(-1, -2) @ (np.cos(a) - 1j * np.sin(a)) / np.sqrt(24)


def cost(change, mass, candidates):
    return np.stack(
        [
            (mass * (1 - np.cos(change + x[..., None] * np.pi * np.arange(1, 6) / 6))).sum(-1)
            for x in candidates
        ]
    )


def verify(rows, beta, sl):
    e, s, q = np.moveaxis(np.stack([x["d"][:, sl] for x in rows]), 1, 0)
    s, q = s * 0.5, q * beta
    waves = [direct(np.stack([x[k][sl] for x in rows])) for k in ("n24", "density24_1")]
    angle = np.angle(waves[1]) - np.angle(waves[0])
    mass = abs(waves[1]) * abs(waves[0])
    initial = cost(angle, mass, [e, e + s, e + q, e - s]).sum((1, 2, 3))
    a, b = np.array(list(combinations(range(19), 2))).T
    de, ds, dq = (v[b] - v[a] for v in (e, s, q))
    errors = cost(angle[b] - angle[a], np.sqrt(mass[b] * mass[a]), [de, de + ds, de + dq, de - ds])
    good = np.abs(de) <= 0.05
    gap = abs(ds - dq)
    limit = np.partition(gap.ravel(), int(0.8 * gap.size))[int(0.8 * gap.size)]
    masks = [
        np.ones_like(good),
        good,
        good & (abs(ds) >= 0.10),
        good & (gap >= 0.10),
        gap >= limit,
        np.broadcast_to((b < 9)[:, None, None], good.shape),
        np.broadcast_to((a > 8)[:, None, None], good.shape),
    ]
    sums = np.stack([initial, *(errors[:, selected].sum(1) for selected in masks)])
    past = []
    for k in range(1, 19):
        x = e[k] + s[:k].mean(0)
        v = (e[k], e[k] + s[k], e[k] + q[k], x, x + q[k] - q[:k].mean(0))
        past.append(cost(angle[k], mass[k], v).sum((1, 2)))
    return sums, np.sum(past, 0), [e.size, *(mask.sum() for mask in masks)]


def run(root, folder, out):
    coeff, cases, data = report.load(folder)
    old = iter(fit.records(folder.parent / "diamagnetic", "heads"))
    offsets = []
    cols = [i.RULES.index(k) for k in ("E", "half", "ion", "reverse")]
    for r, case in enumerate(cases):
        src.guard(root, folder)
        rows = []
        for p in ph.POSITIONS:
            c, t, z = next(old)
            require(case == c and p == t, "Wrong density support")
            rows.append(z)
        for g, region in enumerate(ph.REGIONS.values()):
            err, hist, support = verify(rows, coeff["ion"], region)
            np.testing.assert_array_equal(support, data["support"][r, g])
            offsets.extend(abs(err / data["loss"][r, g, :, 0].sum(-1)[:, cols] - 1).ravel())
            offsets.extend(abs(hist / data["past"][r, g, 0] - 1))
    require(max(offsets) < 1e-10, "Independent I verification failed")
    src.write_json(
        out,
        "verification.json",
        {
            "density_sums": len(offsets),
            "max_relative_error": float(max(offsets)),
            "support_counts": int(data["support"].size),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
