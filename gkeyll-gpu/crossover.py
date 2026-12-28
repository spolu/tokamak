"""Reproduce matched H100 crossovers from public CSVs. Only --reduce needs NumPy."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import median

from score import read_trials, report

CANDIDATE_FIRST = {0, 3, 5, 6}
MODES = ("stock", "direct", "audit")
COMBINED = ("direct", "combined", "audit")
AUDIT = {f"audit-{i}": 12 for i in range(8)}
PLAN = {
    f"c{round_id}-{i}": 10 + ((i in CANDIDATE_FIRST) != bool(round_id))
    for round_id in (0, 1)
    for i in range(8)
}
FIELDS = [f"{s}_{m}" for m in ("M0", "M1", "M2par", "M2perp") for s in ("elc", "ion")] + ["field"]
VIEWS = list(itertools.product(FIELDS, ("dg", "y_mean", "fluctuation"))) + [
    (s, "phase") for s in ("elc", "ion")
]


def placement(trials, combined=False):
    modes = COMBINED if combined else MODES
    if set(trials) != set(AUDIT | PLAN):
        raise ValueError("Expected eight audits and sixteen crossover trials")
    for name, mode in (AUDIT | PLAN).items():
        v = trials[name]
        if not (
            v["mode"] == modes[mode - 10]
            and v["direct_calls"] == (0 if mode == 10 and not combined else 2 * v["rhs"])
            and v["audited_calls"] == (2 * v["rhs"] if mode == 12 else 0)
            and (v["steps"] == 12 if name in AUDIT else v["steps"] > 12)
        ):
            raise ValueError(f"Dispatch mismatch: {name}")
        if combined and (
            v["small_calls"] != (0 if mode == 10 else 2 * v["rhs"])
            or v["audited_flux"] != (2 * v["rhs"] if mode == 12 else 0)
        ):
            raise ValueError(f"Incorrect grid counts: {name}")
    clocks = {trials[name]["us"] for name in PLAN}
    if len(clocks) != 1 or not math.isclose(clocks.pop(), 1.9984687177761977, rel_tol=1e-12):
        raise ValueError("Incorrect matched interval")
    # Order each pair by mode, never by speed or round.
    return [
        tuple(trials[f"c{int(i in CANDIDATE_FIRST) ^ mode}-{i}"] for mode in (0, 1)) for i in range(8)
    ]


def endpoints(rows):
    groups = {key: [[], [], []] for key in VIEWS}
    expected = {
        (a, b, field, part) for a, b in itertools.combinations(PLAN, 2) for field, part in VIEWS
    }
    for r in rows:
        a, b, field, part = (r[k] for k in ("a", "b", "field", "part"))
        item = a, b, field, part
        error = float(r["relative_l2"])
        if item not in expected or not 0 <= error <= 2:
            raise ValueError(f"Duplicate, invalid or unexpected pair: {item}")
        expected.remove(item)
        groups[field, part][PLAN[a] + PLAN[b] - 20].append(error)
    if expected:
        raise ValueError(f"Missing {len(expected)} endpoint comparisons")
    return groups


def endpoint_flag(groups):
    limit = max(groups[0])
    return any(median(g) > limit for g in groups[1:])


def reduce_readback(root, reference, times, out, combined=False):
    import numpy as np
    from summarize import discrepancies, export, load
    from trial import digest

    marker = json.loads((root / "meta/complete.json").read_bytes())
    jobs = AUDIT | PLAN
    if not marker["success"] or sorted(v["job"] for v in marker["results"] if v.get("ok")) != sorted(
        jobs
    ):
        raise ValueError("Incomplete manifest")
    inputs = [
        f"{job}/{f}" for job in jobs for f in ("solver.log", "result.json", "initial.npy", "final.npy")
    ]
    for key in [*inputs, "meta/phase.json"]:
        if digest(root / key) != marker["files"][key]["sha256"]:
            raise ValueError(f"Changed artifact: {key}")
    ref = np.load(reference, allow_pickle=False)
    start, target = json.loads(times.read_bytes())["times"]
    trials, finals = {}, {}
    for name, mode in jobs.items():
        r = json.loads((root / name / "result.json").read_bytes())
        if r["mode"] != mode + (10 if combined else 0) or r["limit"] != (12 if name in AUDIT else 0):
            raise ValueError(f"Wrong controls: {name}")
        row, array = load(root, name, ref, start, target)
        trials[name] = row
        if name in PLAN:
            finals[name] = array
    placement(trials, combined)
    comparisons = list(discrepancies(finals))
    for r in json.loads((root / "meta/phase.json").read_bytes()):
        # Never pass additional worker metadata to a public CSV.
        comparisons.append({k: r[k] for k in ("a", "b", "field", "part", "relative_l2")})
    endpoints(comparisons)
    out.mkdir(exist_ok=False)
    export(out / "audit.csv", [trials[n] for n in AUDIT])
    export(out / "trials.csv", [trials[n] for n in PLAN])
    export(out / "pairs.csv", comparisons)


def read_pairs(root, combined=False):
    audit = read_trials(root / "audit.csv", {"audit"})
    timed = read_trials(root / "trials.csv", (COMBINED if combined else MODES)[:2])
    if set(audit) != set(AUDIT) or set(timed) != set(PLAN):
        raise ValueError("Incorrect trial coverage")
    return audit, placement(audit | timed, combined)


def describe(root, combined=False):
    control, candidate, _ = COMBINED if combined else MODES
    audit, pairs = read_pairs(root, combined)
    with (root / "pairs.csv").open() as stream:
        errors = endpoints(csv.DictReader(stream))
    print("Bitwise checked diffusion calls:", int(sum(r["audited_calls"] for r in audit.values())))
    if combined:
        print("Bitwise checked flux calls:", int(sum(r["audited_flux"] for r in audit.values())))
    report({mode: [p[i] for p in pairs] for i, mode in enumerate((control, candidate))}, True)
    ratios = [a["loop_s"] / b["loop_s"] for a, b in pairs]
    print(f"{control}/{candidate} ratios by slot:", *(f"{x:.4f}" for x in ratios))
    for label, slots in (
        ("all", range(8)),
        (candidate + " first", CANDIDATE_FIRST),
        (control + " first", set(range(8)) - CANDIDATE_FIRST),
    ):
        values = [ratios[i] for i in slots]
        print(f"{label}: {median(values):.4f}× [{min(values):.4f}, {max(values):.4f}]")
    print(f"Symmetric relative L2: median/maximum; {control}, cross, {candidate}")
    flags = tails = 0
    for key, groups in errors.items():
        limit = max(groups[0])
        flag = endpoint_flag(groups)
        flags += flag
        tails += any(max(g) > limit for g in groups[1:])
        stats = "  ".join(f"{median(g):.5g}/{max(g):.5g}" for g in groups)
        print(*key, stats, "FLAG" if flag else "")
    score = median(b["loop_s"] / b["us"] for _, b in pairs)
    wins = sum(r > 1 for r in ratios)
    print(
        f"{score:.3f} s/µs; {wins}/8 improved; {flags}/29 median flags, {tails}/29 maximum excursions"
    )
    print("Advance to second geometry" if score <= 330 and wins == 8 and flags == 0 else "Hold")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path)
    p.add_argument("--combined", action="store_true", help="H100-03: direct vs direct + grid fix")
    p.add_argument("--reduce", nargs=3, type=Path, metavar=("PRIVATE", "REFERENCE", "TIMES"))
    args = p.parse_args()
    root = args.root or Path(__file__).parent / ("h100-03" if args.combined else "h100-02")
    if args.reduce:
        reduce_readback(*args.reduce, root, args.combined)
    describe(root, args.combined)


if __name__ == "__main__":
    main()
