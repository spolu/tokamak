"""Threshold-to-threshold growth, without sub-frame interpolation or a fitted growth rate."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import benchmark, inputs, response


def interval(times, values, lo, hi):
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if (
        times.shape != values.shape
        or times.ndim != 1
        or not len(times)
        or not np.isfinite(times + values).all()
        or times[0] != 0
        or np.any(np.diff(times) <= 0)
        or np.any(values < 0)
        or not values[0] < lo < hi
    ):
        raise ValueError("Invalid onset trace")
    lower = np.flatnonzero(values > lo)
    upper = np.flatnonzero(values > hi)
    if len(upper) == 0:
        return None
    a, b = lower[0], upper[0]
    return times[b] - times[a], max(0.0, times[b - 1] - times[a]), times[b] - times[a - 1]


def run(path, out):
    inputs.guard(path, out)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if {r["run"] for r in rows} != set(benchmark.PANEL):
        raise ValueError("wrong runs")
    records = []
    for sid in benchmark.PANEL:
        for lo, hi in ((1.0e-4, 0.01), (1.0e-5, 0.001), (1.0e-3, 0.01)):
            entry = {"run": sid, "from_rms": lo, "to_rms": hi}
            for model in ("Gkeyll", "fluid"):
                selected = [r for r in rows if r["run"] == sid and r["model"] == model]
                if [int(r["frame"]) for r in selected] != list(range(len(selected))):
                    raise ValueError("missing frame")
                window = interval(
                    [r["us"] for r in selected], [r["ny_over_n0"] for r in selected], lo, hi
                )
                for key, value in zip(
                    ("observed", "minimum", "maximum"), window or (None,) * 3, strict=True
                ):
                    entry[f"{model}_{key}_us"] = value
            a, b = entry["fluid_minimum_us"], entry["Gkeyll_maximum_us"]
            entry["minimum_ratio"] = a / b if a is not None and b else None
            records.append(entry)
    response.output(out, {"growth": records})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.path, args.out)
