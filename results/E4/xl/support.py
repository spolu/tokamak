"""E4 planning: count causal origins from verified E0 indices, without field payloads."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from forecast import e5_inputs, e5_panel, exports, moment13, startup


def count(core, extended, kinetic):
    """The origin t is the last observed frame; prediction starts at t+1."""
    moment13.columns(extended)
    n = len(core["frame"])
    # These are observations about this export, not a resampling rule.
    frames = kinetic["frame"]
    if (
        kinetic["species"] != ["elc", "ion"]
        or any(type(t) is not int for t in frames)
        or frames != list(range(0, n, 5))
    ):
        raise ValueError("Unexpected kinetic coverage")
    for t, time, revision in zip(frames, kinetic["time_s"], kinetic["revision"], strict=True):
        if revision != core["revision"][t] or not math.isclose(
            time, core["time_s"][t], rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("Kinetic clock or revision mismatch")

    def eligible(horizon, history):
        return sum(t >= history - 1 and t + horizon < n for t in frames)

    return Counter(
        runs=1,
        frames=n,
        m3_targets=n - 1,
        reset=n - startup.SUPPORT,
        four=n - startup.SUPPORT - 3,
        kinetic_pairs=len(frames),
        kinetic_targets=eligible(1, 1),
        kinetic_reset=eligible(1, startup.SUPPORT),
        kinetic_four=eligible(4, startup.SUPPORT),
        kinetic_warm_at_exact_tail=int(n >= 100 + 8 and n - 101 in frames),
    )


def audit(root, pins):
    train, valid = e5_panel.training(), exports.cohort("validation")
    if set(pins) != {case.prefix for case in train + valid}:
        raise ValueError("Wrong E0 scope")
    totals, receipts = {}, []
    for name, cases in (("train220", train), ("validation16", valid)):
        counts, rows = Counter(), []
        for case in cases:
            row, objects, (core, extended) = e5_inputs.receipt(root, case, pins)
            key = "kinetic/index.json"
            path = root / case.prefix / key
            exports.verify_file(path, objects[key])
            counts.update(count(core, extended, json.loads(path.read_bytes())))
            rows.append(row)
        receipts.append(rows)
        totals[name] = dict(counts)
    e5_panel.lengths(*receipts)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pins", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, json.loads(args.pins.read_bytes())), indent=2))
