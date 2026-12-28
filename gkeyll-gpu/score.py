"""Recompute the H100 scorecard from public aggregates. Standard library only."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

MODES = ("stock", "grid")


def read_trials(path, modes=MODES):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        name, mode = row.pop("trial"), row.pop("mode")
        if name in result or mode not in modes:
            raise ValueError(f"Invalid trial: {name}")
        v = {k: float(x) for k, x in row.items()}
        if not all(math.isfinite(x) and x >= 0 for x in v.values()):
            raise ValueError(f"Invalid measurement: {name}")
        if not (
            v["steps"] > 0
            and v["stage3"] <= v["stage2"]
            and v["rhs"] == 3 * v["steps"] + 2 * v["stage2"] + v["stage3"]
            and v["flux_calls"] == 2 * v["rhs"]
            and v["wall_s"] >= v["loop_s"] > 0
            and v["us"] > 0
            and v["start_max_rel_l2"] < 1e-10
        ):
            raise ValueError(f"Invalid controls: {name}")
        result[name] = dict(v, mode=mode)
    return result


def group(trials, full):
    if full:
        plan = {f"full-{i}": i % 2 for i in range(8)}
    else:
        plan = {f"s{r}-{i}": (r + i) % 2 for r in range(2) for i in range(6)}
    rows = {m: [] for m in MODES}
    for name, mode in plan.items():
        row = trials.get(name)
        if not row or row["mode"] != MODES[mode] or (not full and row["steps"] != 32):
            raise ValueError(f"Missing or incorrect placement: {name}")
        rows[MODES[mode]].append(row)
    if full and len({trials[k]["us"] for k in plan}) != 1:
        raise ValueError("Unmatched intervals")
    return rows


def report(rows, full):
    print("505→506, single H100" if full else "32-update screens (not matched physical time)")
    stock, candidate = rows
    print(
        f"{'metric':20} {stock + ' [min, max]':32} {candidate + ' [min, max]':32} {stock}/{candidate}"
    )
    metrics = {
        "loop s/µs": lambda v: v["loop_s"] / v["us"],
        "wall s/µs": lambda v: v["wall_s"] / v["us"],
        "loop ms/RHS": lambda v: 1e3 * v["loop_s"] / v["rhs"],
        "transport ms/RHS": lambda v: 1e3 * v["transport_s"] / v["rhs"],
        "loop s/step": lambda v: v["loop_s"] / v["steps"],
        "RHS/µs": lambda v: v["rhs"] / v["us"],
        "simulated µs": lambda v: v["us"],
    }
    if candidate == "direct":
        metrics["diffusion ms/RHS"] = lambda v: 1e3 * (v["diff_e_s"] + v["diff_i_s"]) / v["rhs"]
    for key, measure in metrics.items():
        if not full and key in ("loop s/µs", "wall s/µs"):
            continue
        values = [[measure(v) for v in group] for group in rows.values()]
        cells = [f"{median(v):.5g} [{min(v):.5g}, {max(v):.5g}]" for v in values]
        print(f"{key:20} {cells[0]:32} {cells[1]:32} {median(values[0]) / median(values[1]):.5f}")
    for m, trials in rows.items():
        seconds = sum(v["loop_s"] for v in trials)
        print(m, "pooled % of loop:", end=" ")
        for k in ("coll", "drag", "diff", "transport", "src", "moments", "field"):
            keys = [k + "_e_s", k + "_i_s"] if k in ("diff", "drag") else [k + "_s"]
            print(f"{k} {100 * sum(v[t] for v in trials for t in keys) / seconds:.2f}", end="  ")
        print()


def operator_report(path):
    """One observation per GPU/species, not eight independent experiments."""
    with path.open() as stream:
        data = list(csv.DictReader(stream))
    samples = []
    if len(data) != 32:
        raise ValueError("Incomplete operator replay")
    for trial in ("diff-0", "diff-1"):
        for species in ("elc", "ion"):
            part = [r for r in data if (r["trial"], r["species"]) == (trial, species)]
            if sorted(int(r["rep"]) for r in part) != list(range(8)) or any(
                min(int(r[k]) for k in ("changed_rhs", "changed_cfl")) <= 0 for r in part
            ):
                raise ValueError("Invalid replay checks")
            keys = ("stock_s", "t64_s", "t128_s", "t256_s")
            if not all(0 < float(r[k]) < 10 for k in keys for r in part):
                raise ValueError("Invalid replay times")
            samples.append({k: median(float(r[k]) for r in part) * 1000 for k in keys})
    print("Isolated mapped diffusion, ms/species, medians over four GPU/species cases")
    for k in samples[0]:
        times = [r[k] for r in samples]
        speed = [r["stock_s"] / r[k] for r in samples]
        print(
            f"{k[:-2]:6} {median(times):.4f} ms  {median(speed):.4f}× [{min(speed):.4f}, {max(speed):.4f}]"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).parent / "h100/trials.csv")
    path = parser.parse_args().csv
    trials = read_trials(path)
    if len(trials) not in (12, 20):
        raise ValueError("Expected 12 screens and optionally 8 matched runs")
    if len(trials) == 20:
        report(group(trials, True), True)
    else:
        print("No primary score: no matched physical intervals.")
    report(group(trials, False), False)
    ratios = []
    for i in range(6):
        stock, grid = [trials[f"s{(i + m) % 2}-{i}"] for m in (0, 1)]
        ratios.append((stock["loop_s"] / stock["rhs"]) / (grid["loop_s"] / grid["rhs"]))
    print("Paired screen ms/RHS speedups by GPU:", *(f"{x:.4f}" for x in ratios))
    print(f"Paired median: {median(ratios):.4f}×")
    replay = path.with_name("diffusion.csv")
    if replay.is_file():
        operator_report(replay)


if __name__ == "__main__":
    main()
