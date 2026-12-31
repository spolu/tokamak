"""Describe all prefix-level diagnostics at matched clocks, distinct from endpoint tests."""

import csv
import math
from collections import Counter
from pathlib import Path

from gyrofluid import inputs, response


def matched(source, dest):
    inputs.guard(source, dest)
    with (source / "common.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if int(r["step"]) == 0:
            continue
        flat, actual, rule = [float(r[k]) for k in ("flat", "radial", "rule")]
        if min(flat, actual, rule) <= 0:
            raise ValueError("zero amplitude")
        a = abs(math.log(flat / actual))
        b = abs(math.log(rule / actual))
        out.append(
            r
            | {
                "log_gap_flat": a,
                "log_gap_rule": b,
                "closer": int(b < a),
                "radial_larger": int(actual > flat),
                "rule_larger": int(rule > flat),
                "gap_ratio": b / a if a else None,
            }
        )
    counts = Counter((r["steps"], r["step"]) for r in out)
    summary = []
    for (steps, i), n in sorted(counts.items()):
        group = [r for r in out if r["steps"] == steps and r["step"] == i]
        stats = {
            "steps": steps,
            "step": i,
            "n": n,
            "first_us": min(float(r["us"]) for r in group),
            "last_us": max(float(r["us"]) for r in group),
        }
        for key in ("log_gap_flat", "log_gap_rule"):
            stats["mean_" + key] = sum(r[key] for r in group) / n
        for key in ("closer", "radial_larger", "rule_larger", "no_flags_yet"):
            stats[key] = sum(int(r[key]) for r in group)
        summary.append(stats)
    response.output(dest, {"prefix_scores": out, "prefix_summary": summary})


if __name__ == "__main__":
    import sys

    matched(*map(Path, sys.argv[1:]))
