import numpy as np
import pytest
from results.E3B import analyze


def test_trace_windows_exclude_supplied_and_partial_bins():
    n = len(analyze.TRACE)
    t = np.broadcast_to(np.arange(501)[:, None, None], (501, 3, n))
    full = analyze.bins(t, 0)
    assert full[0, 0, 0] == 5.5 and full[-1, 0, 0] == 495.5
    np.testing.assert_array_equal(analyze.bins(t[1:], 1), full)
    early = analyze.bins(t[4:499], 4)
    assert np.isnan(early[[0, -1]]).all()
    np.testing.assert_array_equal(early[1:-1], full[1:-1])
    later = analyze.bins(t[51:], 51)
    assert np.isnan(later[:5]).all()
    np.testing.assert_array_equal(later[5:], full[5:])


def test_censored_and_truncated_growth_are_not_onset_times():
    assert analyze.onset(np.array([np.nan, 2, 1, 1]), 1) == (40, "left_censored")
    assert analyze.onset(np.array([0, 2, 0, 2, 2]), 1) == (80, "crossed")
    assert analyze.onset(np.array([0, 1, 0, 1]), 1) == (None, "not_reached")
    assert analyze.onset(np.array([0, 1, 0, np.nan]), 1) == (None, "truncated")
    assert analyze.onset(np.zeros(50), 0) == (None, "undefined")


def contrast(delta, a, b, error):
    r = {
        "kappa": 1.2,
        "delta": delta,
        "power_MW": 1,
        "cell": 5,
        "metric": "ne",
        "site": "edge",
        "x_cm": -2.167,
    }
    for key in analyze.VIEWS:
        r[key] = a if key == "A" else b
        r[key + "_se"] = error
        r[key + "_drift"] = 0
        r[key + "_undersampled"] = 0
        if key in analyze.STARTS:
            r[key + "_input"] = np.nan
    return r


def test_matched_contrast_needs_a_stable_sign_and_resolved_reference():
    neg = contrast(-0.15, 20, 20, 0.1)
    pos = contrast(0.15, 22, 21, 0.1)
    (row,) = analyze.contrasts([pos, neg])
    assert row["A"] == 2 and row["B"] == 1 and row["resolved"]
    assert np.isnan(row["cold_input"])
    for change in ({"A": 18}, {"B_se": 0.7}, {"B_se": np.nan}, {"B_undersampled": 1}):
        (revised,) = analyze.contrasts([neg, pos | change])
        assert not revised["resolved"]
    with pytest.raises(ValueError):
        list(analyze.contrasts([neg, pos | {"power_MW": 5}]))
    with pytest.raises(ValueError):
        list(analyze.contrasts([neg, pos, pos]))


def test_keep_missing_pairs_and_undefined_input_baselines_in_denominators(monkeypatch):
    monkeypatch.setattr(analyze, "METRICS", ("ne",))
    neg = contrast(-0.15, 20, 20, 0.1)
    pos = contrast(0.15, 22, 21, 0.1)
    rows = [neg, pos, neg | {"power_MW": 5}, pos | {"power_MW": 5, "long": np.nan}]
    summaries = list(analyze.summary(list(analyze.contrasts(rows)), "contrast"))
    cold, short, long = [r for r in summaries if r["site"] == "pooled" and r["kappa"] == "both"]
    assert all(r["total"] == 2 and r["all_starts_support"] == 1 for r in (cold, short, long))
    assert cold["support"] == 2 and long["support"] == 1
    assert cold["input_support"] == 0 and np.isnan(cold["input_median"])
    assert short["resolved_sign"] == 2 and long["resolved_sign"] == 1


def test_counts_use_forecast_age_and_keep_grid_and_plane_separate():
    from types import SimpleNamespace

    z = {
        "long_grid": np.zeros((460, 6), int),
        "long_mid": np.zeros((460, 6, 3), int),
        "long_invalid": np.zeros((6, 34), int),
    }
    # Absolute frames 399, 400, 500, and 501. Only 400 belongs in the score.
    z["long_grid"][[348, 349, 449, 450], 0] = [1, 2, 4, 8]
    z["long_mid"][349, 0, 0] = 2
    z["long_invalid"][0, 4] = 2
    rules = {"plane_count_limit": np.zeros(6), "grid_fraction_limit": np.ones(6)}
    r = {"first": 51, "last": 510, "failure": "", "violations": ["midplane"]}
    case = SimpleNamespace(sid="v")
    rows = list(analyze.validity(case, z, {"long": r}, rules))
    assert [x["grid_count"] for x in rows if x["channel"] == "ne"] == [15, 7, 2]
    assert [x["frames"] for x in rows[::6]] == [460, 450, 100]
    r["violations"] = []
    with pytest.raises(ValueError, match="Validity record"):
        list(analyze.validity(case, z, {"long": r}, rules))
