"""Deep XL loss pair: authenticated terminal evidence, common C8 controls and replay windows."""

import argparse
from pathlib import Path

import deep_xl as dx
from forecast import exports

from results.E5 import endpoints
from results.E5.startup import endpoint, interim

from . import compare

PAIR = {"mse": dx.MSE, "relative": dx.REL}


def export(source, fields, receipts, ledger, dest):
    cases = exports.cohort("validation")
    endpoint.verify(
        source, ledger, cases, config=dx, revision=compare.PIN, check_inputs=compare.check_pair
    )
    heating = endpoint.thermal(source, cases, slots=8, pair=PAIR)
    summary = endpoint.reduce_pair(
        source,
        fields,
        receipts,
        ledger,
        dest,
        cases=cases,
        slots=8,
        pair=PAIR,
        alternative=dx.REL,
    )
    endpoints.write(dest / "terminal.csv", summary)
    endpoints.write(dest / "heating.csv", heating)


def plot(dest):
    interim.plot_pair(
        endpoints.load(dest, "separatrix"),
        dest / "flux.png",
        compare.LABELS,
        "Deep XL · Does the loss change sustained transport?",
        "Cold: G₀ alone, then feedback. Warm: eight observed frames, then 100 predictions. Missing = nonpositive density blocks the statistic. Negative ratios point inward.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source", type=Path, nargs=4, metavar=("EVIDENCE", "FIELDS", "RECEIPTS", "LEDGER")
    )
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
