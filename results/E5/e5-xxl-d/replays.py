"""E5 XXL-D: authenticated terminal physics, without treating a midpoint as a short fit."""

import argparse
from importlib import import_module
from pathlib import Path

compare = import_module("results.E5.e5-xxl-d.compare")
scale = import_module("results.E5.e5-scale.replays")


def export(dfr, pair, long, short, dest, deployment, *, completed=None, without_stability=False):
    """Include the three historical fits and only the requested completed XXL schedules."""
    chosen = compare.RUNS if completed is None else tuple(completed)
    compare.require(
        len(set(chosen)) == len(chosen) and set(chosen) <= set(compare.RUNS),
        "Wrong XXL-D endpoints",
    )
    names = tuple(k for k in compare.LABELS if k not in compare.RUNS or k in chosen)
    scores, _, sources = compare.reduce(dfr, pair, long, short, deployment, names)
    compare.require(tuple(sources) == names, "Missing terminal comparison")
    scale.export_verified(
        scores,
        sources,
        dest,
        labels=compare.LABELS,
        title_prefix="E5 XXL-D",
        without_stability=without_stability,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dfr", "pair", "long", "short", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deployment", required=True, help="Full Git SHA of the two XXL-D fits")
    parser.add_argument(
        "--completed",
        nargs="*",
        choices=compare.RUNS,
        help="Default: both. Pass a single completed run, or no names for historical controls only.",
    )
    parser.add_argument(
        "--without-stability",
        action="store_true",
        help="Omit only the auxiliary four-power time series. Retain the physical gate checks.",
    )
    export(**vars(parser.parse_args()))
