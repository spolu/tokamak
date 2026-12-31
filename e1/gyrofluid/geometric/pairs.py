"""Paired clocks, spatial location and matched slope response against the prior panel."""

import csv
from collections import defaultdict
from pathlib import Path

from gyrofluid import inputs, response
from gyrofluid.limiter import compare, run
from gyrofluid.spatial.score import require


def displacement(old, new):
    a, b = compare.accepted(old), compare.accepted(new)
    return {
        "old_us": a,
        "new_us": b,
        "ratio": b / a if a and b is not None else None,
        "difference_ns": 1000 * (b - a) if a is not None and b is not None else None,
    }


def summaries(source):
    trials = compare.keyed(source / "runs.csv")
    stops = compare.keyed(source / "stops.csv") if (source / "stops.csv").exists() else {}
    require(set(trials) == {tuple(map(str, k)) for k in run.expected()}, "roster mismatch")
    require(set(stops) == {k for k, r in trials.items() if r["status"] == "stop"}, "wrong stop set")
    return trials, stops


def location(stops, key):
    if key not in stops:
        return ""
    r = stops[key]
    return f"{r['species']}:{r['x']}:{r['z']}:{r['node']}"


def at_clocks(previous, now):
    def keyed(path):
        with path.open() as f:
            rows = list(csv.DictReader(f))

        def key(r):
            return tuple(r[v] for v in ("run", "ny", "frame", "moments", "steps", "k", "step"))

        out = {key(r): r for r in rows}
        require(len(out) == len(rows), "duplicate prefix")
        return out

    before = keyed(previous / "prefix_scores.csv")
    after = keyed(now / "prefix_scores.csv")
    rows = []
    for s, ny, t, k in (
        ("00194", 24, 4, 11),
        ("00194", 48, 4, 11),
        ("00194", 48, 4, 22),
        ("00222", 24, 6, 7),
        ("00222", 48, 6, 7),
        ("00222", 48, 5, 22),
    ):
        for n, i in ((2000, 50), (1000, 50), (2000, 100)):
            key = tuple(map(str, (s, ny, t, 6, n, k, i)))
            row = dict(
                zip(("run", "ny", "frame", "moments", "steps", "k", "step"), key, strict=True)
            )
            for prefix, data in [("old", before), ("new", after)]:
                row[prefix + "_available"] = int(key in data)
                for col in (
                    "us",
                    "flat",
                    "radial",
                    "rule",
                    "log_gap_flat",
                    "log_gap_rule",
                    "closer",
                    "no_flags_yet",
                ):
                    row[prefix + "_" + col] = data.get(key, {}).get(col)
            rows.append(row)
    return rows


def calculate(old, new, paired, out):
    inputs.guard(old, new, paired, out)
    a, stops_a = summaries(old)
    b, stops_b = summaries(new)
    records = []
    pivot = defaultdict(list)
    for k, r in b.items():
        prev = a[k]
        require(prev["duration_us"] == r["duration_us"], "clock mismatch")
        row = dict(zip(compare.LABELS, k, strict=True)) | displacement(prev, r)
        row.update(old_failure=location(stops_a, k), new_failure=location(stops_b, k))
        for name, value in [("old", prev), ("new", r)]:
            for field in (
                "status",
                "screen_pass",
                "active_pass",
                "gram_us",
                "first_active",
                "first_trace",
                "energy_error",
                "min_n",
                "min_T",
            ):
                row[name + "_" + field] = value[field]
        records.append(row)
        pivot[(k[3], k[4])].append(row)
    table = []
    for (arm, m), group in sorted(pivot.items()):
        valid = [x for x in group if x["old_us"] is not None]
        require(len(valid) == sum(x["new_us"] is not None for x in group), "admission drift")
        entry = {
            "arm": arm,
            "moments": m,
            "attempts": len(group),
            "integrated": len(valid),
            "longer": sum(x["difference_ns"] > 1.0e-6 for x in valid),
            "shorter": sum(x["difference_ns"] < -1.0e-6 for x in valid),
        }
        for name in ["old", "new"]:
            ts = [x[name + "_us"] * 1000 for x in valid]
            entry.update(
                {
                    name + "_min_ns": min(ts),
                    name + "_max_ns": max(ts),
                    name + "_complete": sum(x[name + "_status"] == "complete" for x in valid),
                    name + "_pass": sum(int(x[name + "_screen_pass"]) for x in valid),
                    name + "_gram": sum(bool(x[name + "_gram_us"]) for x in valid),
                }
            )
        table.append(entry)
    response.output(out, {"matched": records, "survival": table, "early": at_clocks(old, paired)})


if __name__ == "__main__":
    import sys

    calculate(*map(Path, sys.argv[1:]))
