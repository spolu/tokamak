"""Checks for paired Gkeyll/Deep XL radial profiles and explicit gaps."""

from importlib import import_module

import numpy as np
import pytest

from forecast import exports

fig = import_module("results.E5.deep-xl.fig11")


def test_undefined_density_or_temperature_is_not_zero():
    z = {
        "metrics": ["Te", *fig.METRICS],
        "C_values": np.ones((5, 1)),
        "C_se": np.zeros((5, 1)),
        "C_invalid": np.zeros((6, 1), dtype=int),
        "C_flags": np.zeros((5, 1, 2), dtype=bool),
    }
    z["C_values"][0] = -1
    z["C_values"][2] = z["C_se"][2] = np.nan
    z["C_values"][4] = -2
    assert fig.observation(z, "C_", "phi_rel", 0) == (None, None, None, None, "Te")
    assert fig.observation(z, "C_", "exb_turb", 0) == (-2, 0, 0, 0, "")
    z["C_invalid"][1] = 1
    with pytest.raises(ValueError, match="blocked"):
        fig.observation(z, "C_", "exb_turb", 0)
    z["C_values"][:] = z["C_se"][:] = np.nan
    for metric in fig.METRICS:
        assert fig.observation(z, "C_", metric, 0) == (None, None, None, None, "density")


def test_flags_suppress_uncertainty_not_the_estimate():
    rows = [
        {"mse": "0", "mse_se": "0.2", "mse_short": "0", "mse_gap": ""},
        {"mse": "", "mse_se": "", "mse_short": "", "mse_gap": "density"},
        {"mse": "-1.2", "mse_se": "0.8", "mse_short": "1", "mse_gap": ""},
    ]
    y, err = fig.series(rows, "mse", 100)
    np.testing.assert_equal(y, [0, np.nan, -120])
    np.testing.assert_equal(err, [20, np.nan, np.nan])
    rows[1]["mse_gap"] = ""
    with pytest.raises(ValueError, match="gap"):
        fig.series(rows, "mse", 100)


def test_complete_radial_support_and_matched_clocks():
    rows = [
        {
            "window": w,
            "run": c.sid,
            "power_MW": c.power,
            "kappa": c.kappa,
            "delta": c.delta,
            "first_frame": 400 if w == "age" else 501,
            "last_frame": 499 if w == "age" else 600,
            "metric": metric,
            "cell": i,
            "x_cm": x,
        }
        for c in exports.cohort("validation")
        for w in fig.WINDOWS
        for metric in fig.METRICS
        for i, x in enumerate(fig.X, 1)
    ]
    groups = fig.index(rows[::-1])
    assert len(groups) == 192
    assert groups["age", 1, (1.2, -0.15), "ne_rel"][11]["cell"] == 12
    with pytest.raises(ValueError, match="radial cell"):
        fig.index(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        fig.index(rows + [rows[-1]])
    rows[-1].update(first_frame=500, last_frame=599)
    with pytest.raises(ValueError, match="window"):
        fig.index(rows)
