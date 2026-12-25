"""Paired XXL endpoint physics using the original E5 definitions and archived windows."""

import argparse
from pathlib import Path

from results.E5 import endpoints
from results.E5.grid.curves import read

ROOT = Path(__file__).parent / "physics"
PAIR = {"xxl": "xxl-1.6m", "short": "xxl-1m"}


def export(source, reference, fields, receipts, ledger, dest):
    endpoints.xxl_pair(source, reference, fields, receipts, ledger, dest, alternative=PAIR["short"])


def plot(dest):
    from results.E5 import physics_plots as plots

    rows = read(dest / "profiles.csv")
    contrasts = read(dest / "contrasts.csv")
    keys = ("B", "short", "xxl")
    plots.cases(dest, rows, keys=keys)
    plots.ion(dest, rows, keys=keys)
    plots.startup(dest, rows, keys=keys[1:])
    for window in plots.WINDOWS:
        plots.profiles(dest, rows, window, keys=keys)
        plots.profiles(dest, contrasts, window, contrast=True, keys=keys)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=ROOT)
    cli.add_argument(
        "--source", type=Path, nargs=5, metavar=("SHORT", "REFERENCE", "WARM", "RECEIPTS", "LEDGER")
    )
    args = cli.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
