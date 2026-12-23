"""Post-hoc control: give ridge every uniform n–phi spectral magnitude before any phase."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest
from freerun import inputs, setup

from e9 import paired
from e9.dataset import ORIGINS, PAST, ROSTER, TRAIN
from e9.score import write

from .align_predict import features, view
from .alignment import CASES, GROUPS, HORIZONS, MULT, bands, check, restore


def cross(base, case):
    with np.load(base / case.prefix / "reference.npz", allow_pickle=False) as rec:
        a = rec["moment9"][:, [1, 8], 1, :].astype(float)
    z = (a - a.mean(-1, keepdims=True)) / a.std(-1, keepdims=True)
    f = np.fft.rfft(z, axis=-1) / z.shape[-1]
    return MULT * f[:, 0].conj() * f[:, 1]


def controls(root, cache, dest):
    check(root, cache)
    setup.frozen()
    base = root / "h1/receipts"
    inputs.prepare(base)
    d = restore(cache)
    files = json.loads((cache / "fit/done.json").read_bytes())
    if files["data"] != digest(cache / "values.npz"):
        raise ValueError("Forecast input mismatch")
    spec = np.stack([cross(base, c) for c in CASES])
    np.testing.assert_allclose(bands(spec.real), d["voltage_c"], atol=2e-12)
    np.testing.assert_allclose(bands(spec.imag)[..., :3], d["voltage_q"], atol=2e-12)
    rows = []
    for group in ("validation", "other_train"):
        short = group == "other_train"
        size = len(CASES) if short else len(ROSTER)
        subset = GROUPS[group]
        pilot = cache / "fit" / ("reduced.npz" if short else "full.npz")
        if digest(pilot) != files["files"][pilot.name]:
            raise ValueError("Changed forecasts")
        slots, old = features(d, short)
        original = view(slots, old, "Spectra")
        cols = int(np.any(view(slots, old, "Base")[:TRAIN] != 0, axis=(0, 1, 2)).sum()) * PAST
        targets = d["target"][:size]
        y = targets[:TRAIN].reshape(TRAIN * len(ORIGINS), -1)
        # Same transformation on all panels. DC carries no energy after unweighted centering.
        z = spec[:size]
        mag = paired.standard(paired.history(abs(z[..., 1:])))
        cs, qs = [
            paired.standard(paired.history(s)) for s in (bands(z.real), bands(z.imag)[..., :3])
        ]
        lag = paired.standard(
            paired.history(
                np.concatenate([bands(z.real), bands(z.imag)[..., :3]], axis=-1), delay=40
            )
        )
        terms = {
            "Spectra": [],
            "Voltage": [cs, qs],
            "Magnitude": [mag],
            "InPhase": [mag, cs],
            "Quadrature": [mag, qs],
            "Low": [mag, cs[..., :1], qs[..., :1]],
            "Middle": [mag, cs[..., 1:2], qs[..., 1:2]],
            "High": [mag, cs[..., 2:3], qs[..., 2:3]],
            "Fresh": [mag, cs, qs],
            "Stale": [mag, lag],
        }
        p = {}
        for name, extra in terms.items():
            x = np.concatenate([original, *extra], axis=-1).reshape(len(ORIGINS) * size, PAST, -1)
            pred = paired.ridge(x, y, cols).reshape(targets.shape)
            p[name] = pred[None, subset]
        with np.load(pilot, allow_pickle=False) as frozen:
            for k in ("Spectra", "Voltage"):
                np.testing.assert_allclose(
                    p[k], frozen["ridge_" + k][:, subset], atol=1e-8, rtol=1e-8
                )
        for j, h in enumerate(HORIZONS):
            for k, label in ((2, "rho"), (3, "G")):
                truth = targets[subset, :, j, k]
                for name in ("InPhase", "Quadrature", "Low", "Middle", "High", "Fresh", "Stale"):
                    r = paired.compare(
                        truth, p["Magnitude"][..., j, k], p[name][..., j, k], CASES[subset]
                    )
                    rows.append(
                        {
                            "panel": group,
                            "target": label,
                            "lead_us": 2 * h,
                            "added": name,
                            **{v: r[v] for v in ("gain", "gain_centered", "wins", "sparse")},
                        }
                    )
    write(dest / "magnitude.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "cache", "dest"):
        cli.add_argument(arg, type=Path)
    controls(**vars(cli.parse_args()))
