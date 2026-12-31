"""Paired physical and intervention accounting; no unstated prefix credit."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.limiter import compare
from gyrofluid.spatial.score import require


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def calculate(source, paired, dest):
    inputs.guard(source, paired, dest)
    runs = compare.keyed(source / "runs.csv")
    activity = compare.keyed(source / "activity.csv")
    summary = defaultdict(list)
    for k, r in runs.items():
        if r["status"] == "rejected":
            continue
        summary[k[3:5]].append((r, activity[k]))
    cases = []
    for (arm, d), group in sorted(summary.items()):
        row = {
            "arm": arm,
            "moments": d,
            "n": len(group),
            "completed": sum(r["status"] == "complete" for r, _ in group),
        }
        for name in (
            "screen_pass",
            "active_pass",
            "saved_pass",
            "fixed_P_pass",
            "marginal_pass",
            "untouched_pass",
        ):
            row[name] = sum(int(r[name]) for r, _ in group)
        for k in (
            "mixed",
            "energy",
            "joint",
            "exchange",
            "third",
            "core",
            "inner",
            "raw_corner",
            "proposal_bad",
            "raw_gram",
            "corner",
            "active",
        ):
            row[k + "_runs"] = sum(int(a[k]) > 0 for _, a in group)
        for name in ("moved", "abs_p_net", "abs30", "abs11", "min_t", "alpha", "retained"):
            x = [float(a[name]) for _, a in group if a[name]]
            for metric, fn in [("min", min), ("median", np.median), ("max", max)]:
                row[name + "_" + metric] = fn(x) if x else None
        cases.append(row)

    pairs = read(paired / "refine.csv")
    locations = []
    for key, a in activity.items():
        r = runs[key]
        for tag in ("change", "low", "gram", "transfer", "strict", "hybrid", "bad"):
            if not a[tag + "_kind"]:
                continue
            step = int(a[tag + "_step"])
            phase = int(a[tag + "_phase"])
            x, z, y = map(int, np.unravel_index(int(a[tag + "_cell"]), (36, 16, int(r["ny"]))))
            locations.append(
                {k: r[k] for k in compare.LABELS}
                | {
                    "event": tag,
                    "kind": a[tag + "_kind"],
                    "step": step,
                    "phase": phase,
                    "species": ("elc", "ion")[int(a[tag + "_s"])],
                    "x": x,
                    "y": y,
                    "z": z,
                    "step_start_ns": step * float(r["duration_us"]) * 1.0e3 / int(r["steps"]),
                }
            )
    dashboard = []
    for r in pairs:
        k = tuple(r[t] for t in compare.LABELS if t != "steps")
        a, b = [runs[(*k, s)] for s in ("1000", "2000")]
        rec = {
            k: r[k]
            for k in (
                "run",
                "ny",
                "frame",
                "arm",
                "moments",
                "k",
                "ref_gain",
                "gain_coarse",
                "gain_fine",
                "relative_change",
                "passed",
            )
        }
        physical = bool(int(a["screen_pass"]) and int(b["screen_pass"]))
        require(not int(r["passed"]) or physical, "invalid pair credit")
        rec.update(
            physical=int(physical),
            both_complete=r["endpoints"],
            both_in_band=r["both_in_band"],
            stable_step=int(bool(r["relative_change"]) and float(r["relative_change"]) <= 0.1)
            if r["relative_change"]
            else None,
            no_exchange=int(physical and int(a["fixed_P_pass"]) and int(b["fixed_P_pass"])),
            both_marginal=int(physical and int(a["marginal_pass"]) and int(b["marginal_pass"])),
        )
        dashboard.append(rec)
    require(len(activity) == 112 and len(runs) == 120 and len(dashboard) == 66, "missing cases")
    response.output(dest, {"arms": cases, "first": locations, "paired_gains": dashboard})


if __name__ == "__main__":
    import sys

    calculate(*map(Path, sys.argv[1:]))
