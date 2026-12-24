from pathlib import Path

import numpy as np
import pytest
from results.E5.grid import curves


def test_coverage_failures_and_exact_half():
    ref = [{"flux": [2.0] * 34} for _ in range(16)]
    pred = [{"flux": [1.0] * 34} for _ in range(16)]
    assert curves.flux(pred, ref) == {
        "profiles": 16,
        "median_relative_l1": 0.5,
        "sep_support": 16,
        "half_flux": 16,
    }
    pred[0]["flux"][3] = None
    assert curves.flux(pred, ref)["median_relative_l1"] is None
    assert curves.flux(pred, ref)["half_flux"] == 16
    pred[1] = {"failure": "runaway"}
    pred[2]["flux"][11] = None
    assert curves.flux(pred, ref) == {
        "profiles": 13,
        "median_relative_l1": None,
        "sep_support": 14,
        "half_flux": 14,
    }


def test_full_state_denominator_and_no_partial_mse():
    limits = {"grid_fraction_limit": [1 / curves.N] * 6}
    rows = [{"counts": [0] * 6, "sse": [0.0] * 9} for _ in range(16)]
    rows[0]["counts"][0] = 1
    rows[0]["sse"][0] = 4.0
    rows[1]["counts"][5] = 2
    rows[1]["sse"][7] = 10.0
    passed, mse, fields = curves.admissibility(rows, limits)
    assert passed == 15
    assert mse == pytest.approx(14 / (16 * 9 * curves.N))
    assert sum(fields) == mse
    rows[-1] = {"failure": "nonfinite"}
    assert curves.admissibility(rows, limits) == (14, None, [None] * 9)


def test_power_no_partial_medians():
    powers = {r: {k: 1.0 for k in range(7)} for r in range(3)}
    limits = {"power_log_tolerance": powers}
    ref = [{"power": powers} for _ in range(16)]
    x = curves.power(ref, ref, limits)
    assert len(x) == 21 and set(x.values()) == {(0.0, 1.0)}
    assert all(
        v is None for v, t in curves.power([*ref[:-1], {"power": None}], ref, limits).values()
    )


def test_plot_breaks_at_unscored_checkpoint_without_inventing_zero():
    common = {"model": "xxl-1.6m", "mode": "cold"}
    rows = [
        dict(common, step="380000", half_flux="0", median_relative_l1=""),
        dict(common, step="400000", half_flux="16", median_relative_l1="0.19"),
    ]
    x, y, missing = curves.series(rows, 2, "cold", "half_flux", 1)
    np.testing.assert_array_equal(x[-3:], [380, 390, 400])
    np.testing.assert_array_equal(y[-3:], [0, np.nan, 16])
    np.testing.assert_array_equal(missing[-3:], [False, True, False])
    _, y, missing = curves.series(rows, 2, "cold", "median_relative_l1", 100)
    np.testing.assert_array_equal(y[-3:], [np.nan, np.nan, 19])
    np.testing.assert_array_equal(missing[-3:], [False, True, False])
    with pytest.raises(ValueError, match="checkpoint grid"):
        curves.series(rows + rows, 2, "cold", "half_flux", 1)


def test_three_archived_endpoints():
    root = Path(__file__).resolve().parents[2] / "results/E5/grid"
    rows = curves.read(root / "curves.csv")
    for i, model in enumerate(curves.MODELS):
        tail = {
            r["mode"]: r
            for r in rows
            if r["model"] == model and int(r["step"]) == 40 * curves.STRIDES[i]
        }
        warm = tail["warm"]
        cold = tail["cold"]
        assert int(warm["grid_pass"]) == (11, 0, 0)[i]
        assert int(warm["power_pass"]) == (12, 19, 21)[i]
        assert int(cold["half_flux"]) == (0, 15, 16)[i]
        np.testing.assert_allclose(
            float(warm["correction_mse"]), [1.98146e-7, 5.43976e-7, 3.88042e-7][i], rtol=3e-6
        )
        assert round(float(cold["median_relative_l1"]) * 100, 1) == (77.8, 43.2, 19.4)[i]
        assert round(float(warm["median_relative_l1"]) * 100, 1) == (31.6, 21.4, 14.0)[i]
