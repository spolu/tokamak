"""Verify and compare the terminal physics of M-D, L-D and XL-D offline."""

import argparse
from importlib import import_module
from itertools import combinations
from pathlib import Path

from results.E5 import scorecard, site_errors
from results.E5.grid.curves import load, write

compare = import_module("results.E5.e5-scale.compare")
replays = import_module("results.E5.m-overlap.replays")
stability = import_module("results.E5.m-overlap.stability")
power_tests = import_module("results.E5.m-fghi.replays").power_tests


def export(dfr, pair, dest, deployment, *, control_only=False, without_stability=False):
    names = (compare.D,) if control_only else tuple(compare.LABELS)
    scores, _, sources = compare.reduce(dfr, pair, deployment, names)
    compare.require(tuple(sources) == names, "Wrong model order")
    export_verified(scores, sources, dest, without_stability=without_stability)


def export_verified(
    scores, sources, dest, *, labels=compare.LABELS, title_prefix="E5 scale", without_stability=False
):
    """Reduce only the completed, forecast-verified D fits selected for this comparison."""
    names = tuple(sources)
    compare.require(names == tuple(name for name in labels if name in sources), "Wrong model order")
    replays.export_verified(
        scores, sources, dest, pairs=tuple(combinations(names, 2)), control=compare.D
    )
    rows, diagnostics, clocks = [], [], {}
    full = {row["run"]: row for row in scores if row["scope"] == "full"}
    cases = replays.exports.cohort("validation")
    for model, src in sources.items():
        panel = site_errors.endpoint(src, model, cases, full[model], clocks)
        diagnostics.append({"model": model, **scorecard.physics(src, model, cases, panel)})
        limits = load(src / "panel/calibration.json")["power_log_tolerance"]
        outcomes = [
            load(src / model / "physics" / f"{case.sid}.json")["windows"]["warm"].get("pair")
            for case in cases
        ]
        rows.extend(power_tests(model, outcomes, limits))
    compare.require(len(rows) == 21 * len(names), "Wrong power panel")
    write(dest / "diagnostics.csv", diagnostics)
    write(dest / "power.csv", rows)
    plots = import_module("results.E5.m-overlap.replay_plots")
    plots.overview(dest, labels=labels, title_prefix=title_prefix, penalty=None)
    if without_stability:
        print("Auxiliary four-power time series not requested. Physical gates are unchanged.")
        return
    summary, series = stability.reduce_verified(scores, sources)
    write(dest / "stability.csv", summary)
    write(dest / "stability-series.csv", series)
    stability.plot(series, dest / "stability.png", models=names, labels=labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dfr", "pair", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the L-D and XL-D fits")
    parser.add_argument("--control-only", action="store_true", help="Check with historical M-D only")
    parser.add_argument(
        "--without-stability",
        action="store_true",
        help="Omit the auxiliary four-power time series, not the physical gate checks",
    )
    export(**vars(parser.parse_args()))
