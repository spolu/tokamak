"""Summarize accepted steps, not individual RK attempts, from verified private readbacks."""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path
from statistics import median

from crossover import COMBINED, MODES, PLAN, read_pairs
from trial import digest, require, verify_step


def history(root, name, files, mode, count, start, target):
    key = f"{name}/solver.log"
    path = root / key
    require(digest(path) == files[key]["sha256"], "changed log")
    now = start
    ready = False
    steps = []
    for line in path.read_text().splitlines():
        if line.startswith("PILOT ready "):
            require(not ready and list(map(float, line.split()[2:])) == [mode, 0, start], "start")
            ready = True
        elif line.startswith("PILOT step "):
            require(ready, "missing start")
            values = line.split()[2:]
            now, _ = verify_step(values, len(steps) + 1, now, start, target)
            steps.append((float(values[-1]), now))
    require(len(steps) == count and now == target, "incomplete history")
    return steps


def summary(histories):
    first = [h[0][0] for h in histories]
    pairs = list(itertools.combinations(histories, 2))
    clocks = []
    for a, b in pairs:
        hit = next((i for i, (x, y) in enumerate(zip(a, b), 1) if x[1] != y[1]), None)
        if hit is not None:
            clocks.append(hit)
    return {
        "runs": len(first),
        "distinct_dt": len(set(first)),
        "distinct_clock": len({h[0][1] for h in histories}),
        "min_dt_ns": min(first) * 1e9,
        "median_dt_ns": median(first) * 1e9,
        "max_dt_ns": max(first) * 1e9,
        "range_pct": 100 * (max(first) / min(first) - 1),
        "pairs": len(pairs),
        "different_clocks": len(clocks),
        "median_first_clock_divergence": median(clocks) if clocks else None,
    }


def study(folder, combined):
    experiment = "h100-03" if combined else "h100-02"
    root = folder / "readback"
    marker = json.loads((root / "meta/complete.json").read_bytes())
    require(marker["success"], "missing completion")
    times = json.loads((folder / "inputs.json").read_bytes())["times"]
    _, pairs = read_pairs(Path(__file__).parent / experiment, combined)
    for arm, mode in enumerate((COMBINED if combined else MODES)[:2]):
        runs = []
        for name, code in PLAN.items():
            if code == 10 + arm:
                row = pairs[int(name[-1])][arm]
                require((times[1] - times[0]) * 1e6 == row["us"], "different interval")
                runs.append(
                    history(root, name, marker["files"], code + 10 * combined, row["steps"], *times)
                )
        yield {"experiment": experiment, "mode": mode, **summary(runs)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs=2, metavar=("H100_02", "H100_03"))
    rows = [r for i, folder in enumerate(p.parse_args().folders) for r in study(folder, bool(i))]
    out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
