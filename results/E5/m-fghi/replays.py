"""Read verified A/F/G/H/I replays. No fitting, simulation or substitution of sites."""

import argparse
from importlib import import_module
from itertools import combinations
from pathlib import Path

import numpy as np
from freerun import rules

from results.E5.grid.curves import load, write

compare = import_module("results.E5.m-fghi.compare")
replays = import_module("results.E5.m-overlap.replays")
stability = import_module("results.E5.m-overlap.stability")


def power_tests(model, outcomes, limits):
    """Match the warm gate when resolved. Keep unresolved medians blank."""
    compare.require(len(outcomes) == 16, "Expected 16 warm cases")
    for site, checks in limits.items():
        compare.require(set(checks) == set(rules.POWER), "Expected all seven power signals")
        for field in rules.POWER:
            values = [rules.power_error(p[site], field) if p else None for p in outcomes]
            n = sum(v is not None for v in values)
            error = float(np.median(values)) if n == 16 else None
            yield {
                "model": model,
                "site": site,
                "signal": field,
                "supported": n,
                "median_abs_log_ratio": error,
                "training_p90": checks[field],
                "pass": int(error <= checks[field]) if n == 16 else None,
            }


def export(controls, new, deployment, dest, *, control_only=False, without_stability=False):
    names = (compare.A,) if control_only else tuple(compare.LABELS)
    scores, _, sources = compare.reduce(controls, new, deployment, names)
    compare.require(tuple(sources) == names, "Wrong model order")
    replays.export_verified(scores, sources, dest, pairs=tuple(combinations(names, 2)))
    rows = []
    for model, src in sources.items():
        limits = load(src / "panel/calibration.json")["power_log_tolerance"]
        outcomes = [
            load(src / model / "physics" / f"{case.sid}.json")["windows"]["warm"].get("pair")
            for case in replays.exports.cohort("validation")
        ]
        rows.extend(power_tests(model, outcomes, limits))
    compare.require(len(rows) == 21 * len(names), "Wrong power panel")
    write(dest / "power.csv", rows)
    plots = import_module("results.E5.m-overlap.replay_plots")
    plots.overview(dest, labels=compare.LABELS, title_prefix="M222 objectives", penalty=None)
    if without_stability:
        print("Auxiliary four-power time series not requested. Physical gates are unchanged.")
        return
    summary, series = stability.reduce_verified(scores, sources)
    write(dest / "stability.csv", summary)
    write(dest / "stability-series.csv", series)
    labels = {m: (compare.LABELS[m][0][0], compare.LABELS[m][1]) for m in names}
    stability.plot(series, dest / "stability.png", models=names, labels=labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "new", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the four-fit deployment")
    parser.add_argument("--control-only", action="store_true", help="Check with historical A only")
    parser.add_argument(
        "--without-stability",
        action="store_true",
        help="Omit the auxiliary four-power time series, not the physical gate checks",
    )
    args = parser.parse_args()
    export(
        args.controls,
        args.new,
        args.deployment,
        args.dest,
        control_only=args.control_only,
        without_stability=args.without_stability,
    )
