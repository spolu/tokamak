"""Support and no-future-data contracts for M-0."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m_zero

    return m_zero


def test_chronology_and_future_availability(audit):
    dt = 200000
    time = np.arange(100) * 0.0002
    end = audit.ticks(time[[25, 50, 75]])
    values = np.arange(200.0, dtype=float).reshape(2, 100)
    values[0, 26:39] = np.nan
    got = audit.trailing(time, values, end, dt)
    assert got[0, 0] == 13 and got[1, 1] == 138 and np.isnan(got[1, 0])
    for i, cut in enumerate(end):
        altered = values.copy()
        after = audit.ticks(time) > cut
        altered[:, after] = np.where(np.isfinite(altered[:, after]), np.nan, 1e15)
        np.testing.assert_array_equal(audit.trailing(time, altered, end[: i + 1], dt), got[: i + 1])
    with pytest.raises(ValueError):
        audit.trailing(time, values, end, dt + 1)


def test_by_name_not_ordinal(audit):
    field, clock, channel = audit.m.FIELDS[0], audit.m.CLOCKS[0], audit.m.CHANNELS[0]
    ref = {"channels": {key: ["a", "b"] for key in audit.m.CHANNELS}}
    d = {
        field: np.array([[3.0] * 30, [5.0] * 30]),
        clock: np.arange(30) * 0.0002,
        channel: np.array(["b", "a"]),
    }
    a = {
        field: {"units": "Wb", "_ARRAY_DIMENSIONS": ["flux_loop_channel", "time"]},
        clock: {"units": "s"},
    }
    x, missing = audit.sensors(d, a, ref, np.array([5_000_000]))
    np.testing.assert_array_equal(x[0, :2], [5, 3])
    assert np.isnan(x[0, 2:]).all() and len(missing) == 7
    no_unit = {**a, field: {"_ARRAY_DIMENSIONS": ["flux_loop_channel", "time"]}}
    hidden, omitted = audit.sensors(d, no_unit, ref, np.array([5_000_000]))
    assert np.isnan(hidden).all() and field + ":missing_unit" in omitted
    with pytest.raises(ValueError, match="Unverified units"):
        audit.sensors(d, {**a, field: {**a[field], "units": "T"}}, ref, np.array([5_000_000]))
    d[channel] = np.array(["b", "b"])
    with pytest.raises(ValueError, match="Ambiguous"):
        audit.sensors(d, a, ref, np.array([5_000_000]))


def test_saddle_seconds_need_independent_clock(audit):
    primary, saddle = audit.m.CLOCKS[:2]
    attrs = {primary: {"units": "s"}, saddle: {"units": "S"}}
    d = {primary: np.arange(20) * 0.0002, saddle: np.arange(200) * 0.00002}
    assert audit.clock_verified(d, attrs, saddle)
    d[saddle] += 1e-5
    assert not audit.clock_verified(d, attrs, saddle)


def test_joint_support_and_projection_floor(audit):
    ref = {"r": np.arange(5) * 0.1, "z": np.arange(4) * 0.02}
    a = np.arange(40.0).reshape(2, 4, 5)
    err = audit.errors(a, 1.02 * a, ref)
    np.testing.assert_allclose(list(err.values()), 0.02)
    plan = {
        "min_joint_origins_fraction": 0.4,
        "min_joint_shots_fraction": 0.7,
        "max_median_flux_relative_l2": 0.05,
        "max_median_gradient_relative_l2": 0.1,
    }
    row = {
        "origins": 10,
        "joint": 4,
        "sensor_counts": [80] * 10,
        "valid_fields": 4,
        "supported_sensors": 10,
        "rejected": {"missing": 6},
        "missing": [],
        "svd": err,
        "cosine": err,
    }
    assert audit.summarize([row] * 8, plan)["passed"]
    assert not audit.summarize([{**row, "joint": 3}], plan)["passed"]
    assert not audit.summarize([{**row, "svd": {**err, "gradient": 0.11}}], plan)["passed"]
