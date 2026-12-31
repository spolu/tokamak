"""Strict screens and gain comparisons: no inference on a stopped endpoint."""

import math

import numpy as np
import pytest

from gyrofluid.limiter import compare, score


@pytest.mark.parametrize(
    "region,k,expected", [(10, 1, 4), (11, 1, 0), (11, 3, 0), (11, 2, 4), (35, 2, 4)]
)
def test_trace_region(region, k, expected):
    a = np.zeros((9, 36, 1, 1, 8))
    a[:2, ..., 0] = 1
    a[4:8, ..., 0] = 1
    a[0, region, ..., k] = 0.8
    assert score.active(a) == (expected, expected)


def test_trace_corner():
    q = np.zeros((9, 36, 1, 1, 8))
    q[:2, ..., 0] = 1
    q[4:8, ..., 0] = 1
    q[3, 10, ..., 7] = 0.21
    assert score.active(q) == (0, 8)
    q[3, 10, ..., 7] = 0
    q[3, 11, ..., 7] = 0.21
    assert score.active(q) == (0, 0)


def test_rejection_and_timing():
    q = {"status": "stop", "duration_us": 2, "steps": 1000, "stop_step": 666}
    assert compare.accepted(q) == pytest.approx(1.332)
    assert compare.accepted(q | {"status": "complete"}) == 2
    assert compare.accepted(q | {"status": "rejected"}) is None


def gain(x, ok=1):
    return {
        "ref_gain": "100",
        "gain": str(x) if x is not None else "",
        "screened_hit": int(ok and x is not None and 50 <= x <= 200),
        "inside_band": int(x is not None and 50 <= x <= 200),
        "error_log": abs(math.log(x / 100)) if x else None,
    }


@pytest.mark.parametrize(
    "a,b,ok", [(100, 100, 1), (110, 100, 1), (111, 100, 0), (100, None, 0), (0, 0, 0), (49, 52, 0)]
)
def test_pair(a, b, ok):
    row = compare.pair(gain(a), gain(b))
    assert row["passed"] == ok
    assert not compare.pair(gain(a, 0), gain(b))["passed"]
    if not b:
        assert row["relative_change"] is None


def test_slope_pairs():
    best = compare.slope(gain(10), gain(20), gain(35))
    assert best["closer"] and best["radial_better"]
    assert best["log_error_change"] == pytest.approx(-math.log(2))
    empty = compare.slope(gain(10), gain(None), gain(11))
    assert empty["closer"] is None and empty["radial_better"] is None
    part = compare.slope(gain(10), gain(9), gain(None))
    assert part["closer"] is None and part["radial_better"] == 0
