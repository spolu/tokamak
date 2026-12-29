"""Equal-run profile scores. Missing profiles contribute to bounds, not complete-case medians."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from . import comparison, profiles


def bounds(errors):
    values = np.asarray(errors, dtype="f8")
    profiles.require(
        values.ndim == 1 and values.size > 0 and not np.isinf(values).any() and not (values < 0).any(),
        "Invalid error vector",
    )
    mask = np.isnan(values)
    lower = float(np.median(np.where(mask, 0.0, values)))
    upper = float(np.median(np.where(mask, np.inf, values)))
    return lower, upper if np.isfinite(upper) else None


def profile(window, i):
    profiles.require(not window or tuple(window) == profiles.RADII, "Incomplete acquisition")
    return np.array(
        [window[j][2][i][0] if window and window[j][2][i] else np.nan for j in profiles.RADII]
    )


def errors(ref, model):
    profiles.require(ref.shape == model.shape == (34,), "Radial layout")
    if np.isfinite(ref).all() and np.isfinite(model).all() and np.abs(ref).sum() > 0:
        return float(np.abs(ref - model).sum() / np.abs(ref).sum())
    return None


def summarize(cases):
    profiles.require(
        len(cases) == 220 and all(c["valid"] is not None for c in cases), "Not a terminal panel"
    )
    for key, subset in [("M", cases), ("F", [c for c in cases if c["stop"] == 1000])]:
        n = len(subset)
        profiles.require(n == (220 if key == "M" else 10), "Reference ages")
        for i, k in enumerate(profiles.METRICS):
            ref = np.array([profile(c["G"], i) for c in subset])
            est = np.array([profile(c[key], i) for c in subset])
            diff = est - ref
            e = [errors(r, v) for r, v in zip(ref, est, strict=True)]
            lower, upper = bounds(e)
            count = sum(v is not None for v in e)
            sep = np.abs(diff[:, 11])
            sep_lo, sep_hi = bounds(sep)
            yield {
                "scope": "matched" if key == "M" else "fixed2ms",
                "metric": k,
                "unit": profiles.METRICS[k][1],
                "runs": n,
                "complete": count,
                "paired_radii": int(np.isfinite(diff).sum()),
                "total_radii": n * len(profiles.RADII),
                "median_relative_l1": lower if count == n else None,
                "l1_lower": lower,
                "l1_upper": upper,
                "sep_pairs": int(np.isfinite(sep).sum()),
                "sep_abs_lower": sep_lo,
                "sep_abs_upper": sep_hi,
            }


def export(dest, **kwargs):
    profiles.guard(dest)
    cases = comparison.join(**kwargs)
    rows = list(summarize(cases))
    with dest.open("x") as out:
        table = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "index", "cuts", "geometry", "stats", "dest"):
        parser.add_argument("--" + k, type=Path, required=True)
    export(**vars(parser.parse_args()))
