"""Supplementary direct-field spectra and Gkeyll validity on the complete E3-2 grids."""

import argparse
import os
from pathlib import Path

import numpy as np
from forecast import data
from forecast.exports import cohort, verify_file
from freerun import fidelity, inputs, score, setup

from e0 import moment9

from .fidelity import GKEYLL, OUT, groups, support, write

FIELDS = ("elc_M0", "elc_M1", "phi")
BANDS = ("1-4", "5-8", "9-12")


def bands(z):
    """Mean non-DC binormal mode power in each band, summed over its four bins."""
    if z.ndim != 4 or z.shape[2] != 24:
        raise ValueError("Need 24 periodic binormal cells")
    x = np.moveaxis(z.astype(np.float64), 2, -1)
    power = np.abs(np.fft.rfft(x, axis=-1, norm="forward")) ** 2
    power[..., 1:-1] *= 2
    bins = power[..., 1:].mean(axis=(0, 1, 2))
    np.testing.assert_allclose(bins.sum(), x.var(axis=-1).mean(), rtol=1e-11, atol=1e-28)
    return bins.reshape(3, 4).sum(axis=1)


def raw(z):
    return np.stack([bands(z[:, data.FIELDS.index(k)]) for k in FIELDS])


def summarize(measures):
    result = []
    for group, ids in groups():
        target = np.stack([measures[s]["B"] for s in ids])
        if not (np.isfinite(target) & (target > 0)).all():
            raise ValueError("Unknown target band")
        for name in (GKEYLL, *inputs.endpoints()):
            left = np.stack([measures[s][name] for s in ids])
            q = np.quantile(left / target, (0.1, 0.5, 0.9), axis=0)
            for i, field in enumerate(FIELDS):
                for j, band in enumerate(BANDS):
                    result.append(
                        {
                            "checkpoint": name,
                            "group": group,
                            "runs": len(ids),
                            "field": field,
                            "modes": band,
                            "p10": q[0, i, j],
                            "median": q[1, i, j],
                            "p90": q[2, i, j],
                            "below": int((left[:, i, j] < target[:, i, j]).sum()),
                        }
                    )
    return result


def export(receipts, full, predictions, evidence, out, *, cached=False):
    setup.frozen()
    files, _, refs = fidelity.evidence(evidence)
    panel = inputs.prepare(receipts)
    cases = cohort("validation")
    proofs = fidelity.tails(full, cases) if cached else {}
    measures = {}
    truth_counts = {"A": [], "B": []}
    for case, marker in zip(cases, panel.validation, strict=True):
        sid = case.sid
        if marker != refs[sid]["marker"]:
            raise ValueError("Wrong truth window")
        run = fidelity.window(receipts, full, case, marker, proofs.get(sid))
        samples = {}
        for label, x in zip(("A", "B"), np.split(run.fields[-200:], 2), strict=True):
            # DC is excluded, so subtracting the constant channel offset is unnecessary.
            samples[GKEYLL if label == "A" else "B"] = (
                raw(x)
                / np.array([panel.scales.fields.std[data.FIELDS.index(k)] ** 2 for k in FIELDS])[
                    :, None
                ]
            )
            truth_counts[label].append(moment9.nonpositive(x).sum(axis=(3, 4)))
        for name in inputs.endpoints():
            if any(
                os.path.lexists(p / "HOLD")
                for path in (receipts, full, predictions, evidence, out, Path.cwd())
                for p in (path, *path.parents)
            ):
                raise RuntimeError("Analysis held")
            key = f"{name}/{sid}.npz"
            meta = files[key]
            verify_file(predictions / key, {"bytes": meta["size"], "sha256": meta["sha256"]})
            with np.load(predictions / key, allow_pickle=False) as rec:
                z, reason = score.unpack(rec, run, name)
                if reason:
                    raise ValueError("Incomplete trajectory")
                samples[name] = raw(z)
        measures[sid] = samples
        print("verified direct spectra", sid, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    write(out / "modes.csv", summarize(measures))
    write(
        out / "gkeyll_support.csv",
        [r for label in ("A", "B") for r in support(np.stack(truth_counts[label]), f"gkeyll-{label}")],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipts", "full", "predictions", "evidence"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--cached", action="store_true")
    export(**vars(cli.parse_args()))
