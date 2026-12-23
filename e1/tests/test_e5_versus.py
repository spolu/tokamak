"""Common error units on fixed validation exports, independent of the fit schedule."""

import csv
from pathlib import Path

import numpy as np
import pytest
from results.E5.versus import ORIGINALS, on_scale


def test_rebase_preserves_physical_errors_before_averaging():
    rng = np.random.default_rng(42)
    a, b = np.arange(1, 10), np.arange(9, 0, -1)
    first, second = rng.normal(size=(2, 9))
    prediction, truth = rng.normal(size=(2, 3, 16, 9, 7))

    def mse(mean, std):
        pred = (prediction - mean[:, None]) / std[:, None]
        target = (truth - mean[:, None]) / std[:, None]
        return ((pred - target) ** 2).mean(axis=-1)

    expected = mse(second, b)
    actual = on_scale(mse(first, a), a, b)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    np.testing.assert_allclose(on_scale(actual, b, a), mse(first, a), rtol=1e-12)
    with pytest.raises(ValueError):
        on_scale(actual[:, :, :8], a, b)
    with pytest.raises(ValueError):
        on_scale(actual, a, np.zeros(9))


def test_comparison_retains_published_original_curves():
    root = Path(__file__).resolve().parents[2] / "results"
    with (root / "E5/vs-xl.csv").open() as f:
        rows = list(csv.DictReader(f))
    for run, (folder, _, _) in ORIGINALS.items():
        with (root / "E2d" / folder / "losses.csv").open() as f:
            reference = {
                (r["scope"], r["examples"]): [
                    float(r[k]) for k in ("valid_loss", "valid_h4_loss", "valid_lead_4")
                ]
                for r in csv.DictReader(f)
                if r["job"] == "xl" and int(r["examples"]) > 0
            }
        got = {
            (r["scope"], r["targets"]): [float(r[k]) for k in ("reset", "four", "lead4")]
            for r in rows
            if r["run"] == run
        }
        assert got == reference
