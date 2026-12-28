"""Recalculate E10-C8-R decisions and paired statistics from public per-run tables."""

import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent


def read(key):
    with (HERE / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def audit(test, rows, mapping, a, b):
    gains, by_shape = [], defaultdict(list)
    selected = 0
    for row in rows:
        pilot, key, delta, power = mapping[row["run"]]
        label = test["panel"]
        if label == "pilot8" and not pilot:
            continue
        if label not in ("pilot8", "all220") and pilot:
            continue
        if "=" in label:
            name, number = label.split("=")
            value = {"kappa": key[0], "delta": delta, "power": power}[name]
            if value != float(number):
                continue
        selected += 1
        x, y = float(row[a]), float(row[b])
        if y == 0:
            assert x == 0 and row["count"] == "0"
            continue
        gain = 1 - x / y
        gains.append(gain)
        by_shape[key].append(gain)
    groups = list(map(median, by_shape.values()))
    assert selected == int(test["n"]) and len(gains) == int(test["observed"])
    assert sum(x > 0 for x in gains) == int(test["wins"])
    assert sum(x > 0 for x in groups) == int(test["group_wins"]) and len(groups) == int(
        test["groups"]
    )
    for key, x in (
        ("median", median(gains)),
        ("median_group", median(groups)),
        ("lo", min(gains)),
        ("hi", max(gains)),
    ):
        assert isclose(float(test[key]), x, abs_tol=1e-9, rel_tol=1e-9)
    return (
        len(gains) == selected
        and median(gains) > 0
        and sum(x > 0 for x in gains) * 2 > selected
        and sum(x > 0 for x in groups) * 2 > len(groups)
    )


def main():
    summary = json.loads((HERE / "summary.json").read_bytes())
    mapping = {}
    for row in read("support"):
        delta = float(row["delta"])
        group = (float(row["kappa"]), abs(delta))
        mapping[row["run"]] = bool(int(row["pilot"])), group, delta, float(row["power_MW"])
        assert int(row["terminal_ne_mean"]) == int(row["terminal_ni_mean"]) == 0
    assert len(mapping) == 220 and sum(x[0] for x in mapping.values()) == 8
    assert len({x[1] for x in mapping.values() if not x[0]}) == 27
    tests, data = {}, defaultdict(list)
    for row in read("cases"):
        data[row["window"], row["region"]].append(row)
    assert len(data) == 21 and all(
        len(v) == len({x["run"] for x in v}) == 220 for v in data.values()
    )
    for closed, opened, full, support in zip(
        data["terminal", "closed"],
        data["terminal", "sol"],
        data["terminal", "all"],
        read("support"),
        strict=True,
    ):
        assert closed["run"] == opened["run"] == full["run"] == support["run"]
        frac = float(support["stationary_closed_share"])
        for rule in ("E", "half"):
            part = frac * float(closed[rule])
            assert isclose(part + (1 - frac) * float(opened[rule]), float(full[rule]), abs_tol=1e-9)
            assert isclose(
                part / float(full[rule]), float(support[rule + "_closed_share"]), abs_tol=1e-9
            )
    for test in read("phase"):
        key = test["window"], test["region"]
        if test["signal"] == "spatial" and key in data:
            ref = test["reference"]
            tests[*key, test["panel"], ref] = audit(test, data[key], mapping, "half", ref)
    main_pass = all(tests["terminal", "all", "new212", ref] for ref in ("E", "legacy"))
    assert summary["primary"] == main_pass
    for region in ("closed", "sol", "all"):
        rows = [r for r in data["terminal", region] if not mapping[r["run"]][0]]
        sweep = [
            r
            for r in read("sweep")
            if r["window"] == "terminal"
            and r["region"] == region
            and r["signal"] == "spatial"
            and r["panel"] == "new212"
        ]
        assert len(sweep) == 13
        means = []
        for candidate in sweep:
            label = {"0": "E", "0.5": "half"}.get(candidate["alpha"], "a" + candidate["alpha"])
            err = [float(r[label]) for r in rows]
            means.append(sum(err) / len(err))
            assert isclose(1 - means[-1], float(candidate["mean_skill"]), abs_tol=1e-9)
            assert isclose(1 - median(err), float(candidate["median_skill"]), abs_tol=1e-9)
        assert sweep[means.index(min(means))]["panel_minimum"] == "1"
        if region == "sol":
            assert all(float(r["a0.2"]) < float(r["E"]) for r in rows)
    values = defaultdict(list)
    for row in read("comparisons"):
        values[row["sample"], row["region"]].append(row)
    for row in read("history"):
        values["history", row["region"]].append(row)
    assert len(values) == 27 and all(
        len(v) == len({x["run"] for x in v}) == 220 for v in values.values()
    )
    extra = {}
    for row in read("changes"):
        key = row["sample"], row["region"]
        a, b = row["rule"], row["reference"]
        extra[*key, row["panel"], a, b] = audit(row, values[key], mapping, a, b)
    assert summary["closed_reversal"] == (
        extra["levels", "closed", "new212", "half", "ion"]
        and extra["all", "closed", "new212", "ion", "half"]
    )
    assert summary["closed_hybrid"] == all(
        extra["history", "closed", "new212", "hybrid", r] for r in ("half", "past")
    )
    print(len(tests), "phase and", len(extra), "temporal comparisons; three decisions verified")


if __name__ == "__main__":
    main()
