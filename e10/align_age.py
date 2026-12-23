"""Post-hoc sensitivity to different terminal times in opposite-triangularity pairs."""

import argparse
from pathlib import Path

import numpy as np
from freerun import inputs, setup

from e9.score import write

from .alignment import CASES, check, restore


def match(times):
    slots = np.rint(times / 2).astype(int)
    if np.max(abs(times - 2 * slots)) >= 0.05 or np.any(np.diff(slots) != 1):
        raise ValueError("Off nominal time grid")
    common, i, j = np.intersect1d(*slots, return_indices=True)
    if len(common) < 60:
        raise ValueError("Insufficient common age")
    return i, j


def main(root, cache, dest):
    check(root, cache)
    setup.frozen()
    base = root / "h1/receipts"
    inputs.prepare(base)
    d = restore(cache)
    t, revision = [], []
    for c in CASES:
        with np.load(base / c.prefix / "reference.npz", allow_pickle=False) as rec:
            t.append(rec["time_s"] * 1e6)
            revision.append(str(rec["reference_revision"]))
    if len(set(revision)) != 1:
        raise ValueError("Different terminal revisions")
    t = np.stack(t)
    low = d["H"] * d["c"][..., 0]
    signals = {
        "G": d["G"],
        "rho": d["rho"],
        "H": d["H"],
        "low_G": low,
        "rest_G": d["G"] - low,
        "low_rho": d["c"][..., 0],
        "low_cos": d["c"][..., 0] / d["spectra"][..., 12],
        "uniform_periodic_low": d["periodic_bands"][..., 0],
    }
    rows = []
    for i, c in enumerate(CASES):
        if c.delta < 0:
            continue
        (j,) = [
            a
            for a, r in enumerate(CASES)
            if (r.kappa, r.delta, r.power) == (c.kappa, -c.delta, c.power)
        ]
        a, b = match(t[[i, j]])
        for period, count in [("overlap", len(a)), ("last120", 60)]:
            x, y = a[-count:], b[-count:]
            rows.append(
                {
                    "positive": c.sid,
                    "negative": CASES[j].sid,
                    "period": period,
                    "frames": count,
                    "end_difference_us": round(t[i, -1] - t[j, -1]),
                    "max_clock_difference_us": abs(t[i, x] - t[j, y]).max(),
                    **{k: (z[i, x] - z[j, y]).mean() for k, z in signals.items()},
                }
            )
    write(dest / "matched-age.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "cache", "dest"):
        cli.add_argument(arg, type=Path)
    main(**vars(cli.parse_args()))
