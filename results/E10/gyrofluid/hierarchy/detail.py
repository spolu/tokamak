"""Traceable comparisons across the two releases. No simulation or fitting."""

import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def key(row):
    return row["run"], row["test"], int(row["moments"]), int(row["steps"])


def index(rows):
    by_key = {key(row): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError("duplicate attempt")
    return by_key


def load(path):
    earlier = path / "first"
    later = path / "corrected"
    a, b = index(read(earlier / "runs.csv")), index(read(later / "runs.csv"))
    if len(a) != 64 or set(b) != {k for k in a if k[2] >= 9}:
        raise ValueError("incomplete order comparison")
    if any(
        (v["status"], v["sample_screen"])
        != (("rejected", "origin") if k[1] == "late" else ("complete", "pass"))
        for bank in (a, b)
        for k, v in bank.items()
    ):
        raise ValueError("screen or coverage changed")
    for test in ("admission.csv",):
        if (earlier / test).read_bytes() != (later / test).read_bytes():
            raise ValueError("different admissions")
    diffs = []
    for k, row in b.items():
        if k[1] == "late":
            continue
        old = a[k]
        if row["ref_gain"] != old["ref_gain"]:
            raise ValueError("different targets")
        gain = float(row["gain"]) if row["gain"] else None
        before = float(old["gain"]) if old["gain"] else None
        diffs.append(
            {
                "run": k[0],
                "test": k[1],
                "moments": k[2],
                "steps": k[3],
                "old_gain": before,
                "new_gain": gain,
                "relative_change": gain / before - 1 if before else None,
                "exchange_change": float(row["exchange"]) - float(old["exchange"]),
            }
        )
    series = {name: read(earlier / (name + ".csv")) for name in ("samples", "errors", "refine")}
    for name, first in series.items():
        series[name] = [v for v in first if int(v["moments"]) < 9] + read(later / (name + ".csv"))
    results = []
    for k, row in sorted((a | b).items()):
        if k[1] == "late":
            continue
        trace = [v for v in series["samples"] if key(v) == k]
        x = trace[-1]
        errors = [v for v in series["errors"] if key(v) == k and v["frame"] == x["frame"]]
        if len(errors) != (9 if k[2] == 4 else 17):
            raise ValueError("field order")
        if errors[8]["field"] != "phi":
            raise ValueError("wrong potential")

        def group(lo, hi, metric="fluct_l2", errors=errors):
            vals = errors[lo:hi]
            return median(float(v[metric]) for v in vals) if vals else None

        ref = [v for v in series["refine"] if (v["run"], v["test"], int(v["moments"])) == k[:3]]
        if len(ref) != (9 if k[2] == 4 else 13):
            raise ValueError("missing step match")
        results.append(
            {
                "run": k[0],
                "test": k[1],
                "moments": k[2],
                "steps": k[3],
                "gain": row["gain"],
                "ref_gain": row["ref_gain"],
                "log_error": row["abs_log_error"],
                "persistence_log_error": abs(np.log(float(row["ref_gain"])))
                if row["ref_gain"]
                else None,
                "ne_fluct": x["ne"],
                "ref_fluct": x["ref_ne"],
                "gamma": x["gamma"],
                "ref_gamma": x["ref_gamma"],
                "nine_l2": group(0, 9),
                "nine_vs_persistence": group(0, 9, "fluct_vs_persistence"),
                "raw3_l2": group(9, 13),
                "heat_l2": group(13, 17),
                "heat_vs_persistence": group(13, 17, "fluct_vs_persistence"),
                "ne_l2": group(0, 1),
                "phi_l2": group(8, 9),
                "step_l2": max(float(v["relative_l2"]) for v in ref[:9]),
                "step_fluct_l2": max(float(v["fluct_l2"]) for v in ref[:9]) if k[1] != "cold" else None,
            }
        )
    return {"comparison": results, "work_change": diffs}


def save(path, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for name, rows in load(path).items():
        with (dest / (name + ".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    save(args.tables, args.out)
