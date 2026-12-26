import numpy as np
import pytest
from results.E5.deep.cold import extract, tables

from freerun import startup_metrics as sm


def test_bins_pair_by_native_frame_excluding_initial_and_keep_partial_end():
    truth = np.arange(44.0)[:, None, None] * np.ones((1, 3, len(sm.TRACE)))
    cold = truth[1:].copy()
    cold[3, 1, sm.TRACE.index("Ti")] = np.nan
    counts = np.zeros((43, 6), int)
    counts[-1, 2] = 123
    rows = list(extract.bins("case", truth, cold, counts, 30))
    assert [(r["first"], r["last"]) for r in rows] == [(1, 20), (21, 40), (41, 43)]
    assert [r["gkeyll_ne"] for r in rows] == [10.5, 30.5, 42]
    assert all(r["cold_ne"] == r["gkeyll_ne"] for r in rows)
    assert np.isnan(rows[0]["cold_Ti"]) and rows[0]["gkeyll_Ti"] == 10.5
    assert rows[-1]["invalid_Tpar_e"] == 123
    with pytest.raises(ValueError, match="Unpaired"):
        list(extract.bins("case", truth[1:], cold, counts, 30))


def test_radial_median_keeps_missing_run_and_rejects_bad_support():
    values = np.arange(1.0, 17.0)
    np.testing.assert_array_equal(tables.median_range(values), [8.5, 8.5])
    values[-1] = np.nan
    np.testing.assert_array_equal(tables.median_range(values), [7.5, 8.5])
    with pytest.raises(ValueError):
        tables.median_range(values[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        tables.index([{"run": "one"}] * 2, "run")


def test_deep_cold_panel_matches_terminal_profiles_and_grid_counts():
    ids, curves, errors, flux = tables.panel()
    traces, rates = tables.histories(ids)
    assert len(traces) == len(ids) == 16
    assert sum(x["last"][-1] for x in traces) == 12640
    assert sum(len(x["last"]) for x in traces) == 638
    assert (flux["tail"] >= 0.5).sum() == 15
    assert [s for s, v in zip(ids, flux["tail"], strict=True) if v < 0] == ["00047"]
    missing = np.flatnonzero(~np.isfinite(curves["exb_turb"]["cold_deep"][ids.index("00047")]))
    np.testing.assert_array_equal(missing + 1, [1, 10, 11, 28, 29, 30, 31])
    np.testing.assert_allclose(
        tables.median_range(errors["Qi", "cold_deep"]), [0.81496, 0.83184], atol=2e-6
    )
    np.testing.assert_array_equal((rates.max(2) <= 1).sum(1), [0, 0, 4])
    assert (rates[1, :, 2:4] > 1).all()
