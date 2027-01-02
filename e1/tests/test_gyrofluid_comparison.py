"""Synthetic checks only; see reproduction notes for paired archive checks."""

import numpy as np
import pytest

from forecast.exports import cohort
from freerun.startup_metrics import METRICS
from gyrofluid.comparison import FITS, aggregate, estimates, panel, pilot_scores, score


def test_signed_score_and_missing_support():
    g = np.ones((6, 34))
    g[5, ::2] = -1
    g[4] = 0
    assert score(g, -g) == [2.0, 2.0, 2.0, 2.0, None, 2.0]
    f = g.copy()
    f[0, 2] = np.nan
    with pytest.raises(ValueError):
        score(g, f)
    f[:, 2] = np.nan
    assert score(g, f) == [None] * 6


def test_units_and_thermal_flags():
    invalid = np.zeros((6, 34))
    invalid[4, 2] = 1
    z = {"metrics": METRICS, "k_invalid": invalid, "k_values": np.ones((15, 34))}
    z["k_values"][METRICS.index("Qi")] = -1.0
    a = estimates(z, "k")
    np.testing.assert_allclose(
        np.array(a)[:, 2], [1.0e-18, 1.0, 1.0, 1.0e-20, 0.001, -0.001], atol=0.0
    )
    invalid[1, 2] = 1
    with pytest.raises(ValueError):
        estimates(z, "k")
    z["k_values"][:, 2] = np.nan
    assert all(r[2] is None for r in estimates(z, "k"))


def test_no_cross_window_comparisons():
    case = cohort("pilot")[0]
    g = np.ones((6, 34))
    for key, n in [
        ("node", 100),
        ("projected", 100),
        ("warm", 1),
        ("pilot", 1),
        ("tail", 1),
        ("age", 1),
    ]:
        with pytest.raises(ValueError):
            panel(case, key, np.arange(n), g, {"m": g})
    with pytest.raises(ValueError):
        panel(case, "tail", np.arange(100)[::-1], g, {"m": g})


def test_export_contains_only_pilot_scores():
    case = cohort("pilot")[0]
    g = np.ones((6, 34))
    sample = panel(case, "node", [0.000032], g, {"m": 1.5 * g})
    rows = list(pilot_scores([sample, {"mode": "warm"}]))
    assert len(rows) == 1 and rows[0]["first_us"] == rows[0]["last_us"] == 32.0
    assert rows[0]["Qi"] == 0.5 and "truth" not in rows[0] and "models" not in rows[0]


def test_bounds_keep_missing_cases():
    batch = []
    for mode in ("tail", "age", "warm"):
        for i in range(16):
            v = i + 1 if i < 15 else None
            batch.append(
                {
                    "mode": mode,
                    "id": i,
                    "errors": {model: [v] * 5 + [None] for model, _ in FITS.values()},
                }
            )
    rows = aggregate(batch)
    assert len(rows) == 72
    assert (rows[0]["complete"], rows[0]["lower"], rows[0]["upper"]) == (15, 7.5, 8.5)
    assert (rows[5]["complete"], rows[5]["lower"], rows[5]["upper"]) == (0, 0, None)
    with pytest.raises(ValueError):
        aggregate(batch[:-1])
