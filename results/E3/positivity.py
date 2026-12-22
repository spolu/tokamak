"""Explain reported electron parallel-temperature violations without changing eligibility."""

import argparse
import csv
from pathlib import Path

import numpy as np
from forecast.exports import cohort, verify_file
from freerun import fidelity, inputs, setup

from .fidelity import GKEYLL, OUT, write


def classify(n, first, second):
    """Split the failed moment inequality at positive density into disjoint causes."""
    bad = (n > 0) & (n * second <= first**2)
    return np.stack([(bad & mask).sum(axis=(0, 2, 3)) for mask in (second <= 0, second > 0)])


def export(receipts, full, predictions, evidence, out, *, cached=False):
    setup.frozen()
    files, _, refs = fidelity.evidence(evidence)
    panel = inputs.prepare(receipts)
    cases = cohort("validation")
    proofs = fidelity.tails(full, cases) if cached else {}
    fields = (0, 2, 4)
    scales = panel.scales.fields
    totals = {m: np.zeros((2, 36), dtype=int) for m in (GKEYLL, "gkeyll-B", *inputs.endpoints())}
    for case, marker in zip(cases, panel.validation, strict=True):
        sid = case.sid
        if marker != refs[sid]["marker"]:
            raise ValueError("Wrong truth window")
        run = fidelity.window(receipts, full, case, marker, proofs.get(sid))
        for name, x in zip((GKEYLL, "gkeyll-B"), np.split(run.fields[-200:], 2), strict=True):
            totals[name] += classify(*(x[:, j].astype(float) for j in fields))
        for name in inputs.endpoints():
            key = f"{name}/{sid}.npz"
            meta = files[key]
            verify_file(predictions / key, {"bytes": meta["size"], "sha256": meta["sha256"]})
            with np.load(predictions / key, allow_pickle=False) as rec:
                z = rec["standardized"]
                if z.shape != (100, 9, 36, 24, 16) or str(rec["failure"]):
                    raise ValueError("Missing leads")
                totals[name] += classify(*(z[:, j] * scales.std[j] + scales.mean[j] for j in fields))
    expected = {}
    for filename in ("invalid_support.csv", "gkeyll_support.csv"):
        with (out / filename).open() as stream:
            for row in csv.DictReader(stream):
                if row["axis"] == "cell":
                    expected[row["checkpoint"], int(row["index"])] = int(row["Tpar_e"])
    data = []
    for name, counts in totals.items():
        for cell, (negative, excess) in enumerate(counts.T):
            if expected.pop((name, cell)) != negative + excess:
                raise ValueError("Disagreement with frozen counts")
            data.append(
                {
                    "checkpoint": name,
                    "cell": cell,
                    "nonpositive_M2par": negative,
                    "positive_M2par": excess,
                }
            )
    if expected:
        raise ValueError("Unmatched counts")
    write(out / "positivity.csv", data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipts", "full", "predictions", "evidence"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--cached", action="store_true")
    export(**vars(cli.parse_args()))
