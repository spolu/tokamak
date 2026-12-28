"""Reproduce the six single-L40S controls from public clocks and aggregate timers."""

import csv
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
RUNS = {"low": "00045", "high": "00225", "pt": "00253"}
BRANCHES = ("d0", "d1")


def rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def controls():
    for r in rows(RESULTS / "E3/restart-clocks.csv"):
        if r["nominal_us"] == "32" and r["branch"] in BRANCHES:
            yield (RUNS[r["state"]], r["branch"]), r
    for r in rows(RESULTS / "E10/sep/phase/audit.csv"):
        # NT controls are the same two E3 high runs. Exclude all modified arms.
        if r["arm"] in ("pt-d0", "pt-d1"):
            yield (
                (RUNS["pt"], r["arm"][3:]),
                dict(r, steps=r["accepted"], actual_us=r["duration_us"], solver_s=r["wall_to_final_s"]),
            )


def measurements():
    clocks = list(controls())
    timers = list(rows(HERE / "l40s.csv"))
    expected = sorted((run, b) for run in RUNS.values() for b in BRANCHES)
    if (
        sorted(k for k, _ in clocks) != expected
        or sorted((r["run"], r["branch"]) for r in timers) != expected
    ):
        raise ValueError("Expected one clock and one timer row per unchanged control")
    by_key = dict(clocks)
    for timer in timers:
        key = timer["run"], timer["branch"]
        c = by_key[key]
        steps, rhs, s2, s3 = (int(c[k]) for k in ("steps", "rhs", "stage2", "stage3"))
        if (steps, rhs) != (int(timer["steps"]), int(timer["rhs"])):
            raise ValueError(f"Timer/clock mismatch: {key}")
        # A stage-3 failure increments BOTH counters in the pinned RK3 implementation.
        if not (steps > 0 and s2 >= s3 >= 0 and rhs == 3 * steps + 2 * s2 + s3):
            raise ValueError(f"Bad RK accounting: {key}")
        times = {k: float(v) for k, v in timer.items() if k.endswith("_s")}
        wall, us = float(c["solver_s"]), float(c["actual_us"])
        if not (31.9 < us < 32.1 and times["loop_s"] <= wall and isfinite(wall)):
            raise ValueError(f"Bad endpoint: {key}")
        if not all(0 < t <= times["loop_s"] for t in times.values()):
            raise ValueError(f"Bad timer: {key}")
        yield dict(run=key[0], steps=steps, rhs=rhs, wall_s=wall, us=us, **times)


def main():
    data = list(measurements())
    print("run    wall h/run  wall s/us  steps/us  RHS/step  retry RHS  loop ms/RHS")
    for run in RUNS.values():
        pair = [r for r in data if r["run"] == run]
        wall, us, steps, rhs, loop = (
            sum(r[k] for r in pair) for k in ("wall_s", "us", "steps", "rhs", "loop_s")
        )
        print(
            f"{run}  {wall / len(pair) / 3600:10.3f}  {wall / us:9.1f}  {steps / us:8.1f}  {rhs / steps:8.3f}"
            f"  {1 - 3 * steps / rhs:9.1%}  {1000 * loop / rhs:11.1f}"
        )
    print("\nTimer ranges across individual runs (% of update loop; not additive)")
    for k in data[0]:
        if k.endswith("_s") and k not in ("loop_s", "wall_s"):
            shares = [r[k] / r["loop_s"] for r in data]
            print(f"{k[:-2]:20} {min(shares):6.2%} – {max(shares):6.2%}")


if __name__ == "__main__":
    main()
