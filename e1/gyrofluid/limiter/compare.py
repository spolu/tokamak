"""Paired comparisons. Failed trajectories never enter endpoint scores."""

import csv
import math
from pathlib import Path

from gyrofluid import inputs, response
from gyrofluid.limiter import run
from gyrofluid.spatial.score import require

LABELS = ("run", "ny", "frame", "arm", "moments", "steps")


def keyed(path, extra=()):
    inputs.guard(path)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    out = {tuple(row[k] for k in (*LABELS, *extra)): row for row in rows}
    require(len(out) == len(rows), "duplicate key")
    return out


def accepted(row):
    if row["status"] == "rejected":
        return None
    if row["status"] == "complete":
        return float(row["duration_us"])
    return float(row["duration_us"]) * int(row["stop_step"]) / int(row["steps"])


def clocks(a, b):
    def details(r, stem):
        return {
            stem + "_" + key: r[key]
            for key in ("status", "screen_pass", "gram_step", "first_trace")
        } | {stem + "_us": accepted(r)}

    dt = None if None in (accepted(a), accepted(b)) else accepted(b) - accepted(a)
    return details(a, "control") | details(b, "test") | {"change_us": dt}


def pair(a, b):
    gain_a = float(a["gain"]) if a["gain"] else None
    gain_b = float(b["gain"]) if b["gain"] else None
    requires_end = gain_a is not None and gain_b is not None
    change = abs(gain_b - gain_a) / gain_b if requires_end and gain_b else None
    physical = requires_end and int(a["screened_hit"]) and int(b["screened_hit"])
    return {
        "ref_gain": a["ref_gain"],
        "gain_coarse": gain_a,
        "gain_fine": gain_b,
        "endpoints": int(requires_end),
        "relative_change": change,
        "both_in_band": int(requires_end and int(a["inside_band"]) and int(b["inside_band"])),
        "passed": int(bool(physical and change is not None and change <= 0.1)),
    }


def slope(flat, radial, rule):
    f, r, u = [float(x["gain"]) if x["gain"] else None for x in (flat, radial, rule)]
    fields = {"ref_gain": flat["ref_gain"], "flat": f, "radial": r, "rule": u}
    values = dict.fromkeys(
        ("log_error_change", "rule_vs_radial", "flat_vs_radial", "closer", "radial_better")
    )
    if f and r:
        change = float(radial["error_log"]) - float(flat["error_log"])
        values.update(
            log_error_change=change,
            radial_better=int(change < 0),
            flat_vs_radial=abs(math.log(f / r)),
        )
        if u:
            gap = abs(math.log(u / r))
            values.update(rule_vs_radial=gap, closer=int(gap < values["flat_vs_radial"]))
    return fields | values


def summarize(legacy, reduced, dest):
    inputs.guard(legacy, reduced, dest)
    prior = keyed(legacy / "runs.csv")
    trials = keyed(reduced / "runs.csv")
    gains = keyed(reduced / "gains.csv", ("k",))
    require(set(trials) == {tuple(map(str, key)) for key in run.expected()}, "trial identity")
    paired = []
    stops = []
    steps = []
    slope_rows = []
    spatial = []
    for key, b in trials.items():
        sid, ny, tag, arm, k, n = key
        label = dict(zip(LABELS, key, strict=True))
        if arm in run.WEIGHTED:
            control = run.WEIGHTED[arm]
            a = trials[(sid, ny, tag, control, k, n)]
            paired.append(label | {"control": control} | clocks(a, b))
        if arm in ("cold", "native", "flat"):
            control = "contrast" if arm == "flat" else arm
            a = prior[(sid, ny, tag, control, k, n)]
            spatial.append(label | {"control": control} | clocks(a, b))
        if n == "1000" and tag != "0":
            c = trials[(*key[:5], "2000")]
            stops.append({k: v for k, v in label.items() if k != "steps"} | clocks(b, c))
    for key, a in gains.items():
        sid, ny, tag, arm, k, n, mode = key
        label = dict(zip((*LABELS, "k"), key, strict=True))
        if n == "1000":
            b = gains[(*key[:5], "2000", mode)]
            require(a["ref_gain"] == b["ref_gain"], "reference drift")
            steps.append({k: v for k, v in label.items() if k != "steps"} | pair(a, b))
        if arm == "flat":
            ks = [(sid, ny, tag, alt, k, n, mode) for alt in ("flat", "radial", "rule")]
            rows = [gains[i] for i in ks]
            require(len({x["ref_gain"] for x in rows}) == 1, "unmatched slopes")
            passes = [int(trials[i[:6]]["screen_pass"]) for i in ks]
            slope_rows.append(
                {k: v for k, v in label.items() if k != "arm"}
                | slope(*rows)
                | {"flat_radial_physical": int(all(passes[:2])), "all_physical": int(all(passes))}
            )
    require(
        (len(paired), len(spatial), len(stops), len(steps), len(slope_rows))
        == (32, 38, 56, 66, 12),
        "missing pairs",
    )
    response.output(
        dest,
        {"work": paired, "spatial": spatial, "timing": stops, "refine": steps, "slope": slope_rows},
    )


if __name__ == "__main__":
    import sys

    summarize(*map(Path, sys.argv[1:]))
