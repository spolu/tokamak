"""Verify terminal M222 endpoints and compare only the four planned penalty weights."""

import argparse
from importlib import import_module
from itertools import combinations
from pathlib import Path

from results.E5.grid.curves import write

compare = import_module("results.E5.m-real.compare")
replays = import_module("results.E5.m-overlap.replays")
stability = import_module("results.E5.m-overlap.stability")


def export(controls, df, pair, deployment, dest, *, controls_only=False):
    """Allow an explicit A/D validation of the reducer; never silently drop a new fit."""
    names = (compare.A, compare.D) if controls_only else tuple(compare.LABELS)
    scores, _, sources = compare.reduce(controls, df, pair, deployment, names)
    compare.require(tuple(sources) == names, "Wrong model order")
    replays.export_verified(scores, sources, dest, pairs=tuple(combinations(names, 2)))
    plots = import_module("results.E5.m-overlap.replay_plots")
    plots.overview(dest, labels=compare.LABELS, title_prefix="M222", penalty="λR")
    summary, series = stability.reduce_verified(scores, sources)
    write(dest / "stability.csv", summary)
    write(dest / "stability-series.csv", series)
    weights = {compare.A: 0, compare.D: 1, **compare.mo.WEIGHTS}
    labels = {m: (f"λ = {weights[m]}", compare.LABELS[m][1]) for m in names}
    stability.plot(series, dest / "stability.png", models=names, labels=labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "df", "pair", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the weight pair")
    parser.add_argument("--controls-only", action="store_true", help="Test with historical A/D")
    args = parser.parse_args()
    export(
        args.controls,
        args.df,
        args.pair,
        args.deployment,
        args.dest,
        controls_only=args.controls_only,
    )
