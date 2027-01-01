"""Check the static reserve calculation, controls and cold localization."""

from decimal import Decimal as D

import numpy as np
import pytest

from gyrofluid.geometric.reference import HATS
from gyrofluid.inner import dynamics, effect, location, reserve


def test_reserve_matches_fixed_momentum_zero():
    v = np.tile([1.25, 0.0, 4.0, 1.0], (2, 8, 1))
    v[1, 2] = [-0.001, 0.006, 1.3, 1.0]
    raw = HATS @ v
    j = np.array([2.0, 2.1, 2.0, 2.1, 3.0, 3.1, 3.0, 3.1])
    r = reserve.precision(raw, j, 1, 2, 60)
    assert r == reserve.precision(raw, j, 1, 2, 90)
    assert r["component"] == "energy"
    assert 0 < r["critical_dn"] < r["repaired_n"] and r["Q"] > 0
    n = r["repaired_n"]
    h = r["Q"] + 0.006**2 / (2 * n)
    assert n - 0.006**2 / (2 * h) == pytest.approx(r["critical_dn"], abs=1e-19)
    trial = reserve.buffer(raw, j)
    assert trial["buffered_bad"] == 0 and 0 < trial["extra"] < 2.0e-12
    assert trial["line_error"] < 1.0e-14 and trial["charge_error"] < 1.0e-14


def test_buffer_identity_and_anchor():
    a = np.tile([1.0, 0.0, 3.0, 1.0], (2, 8, 1))
    z = reserve.buffer(a, np.ones(8))
    assert z["changed"] == z["nominal_bad"] == z["buffered_bad"] == z["extra"] == 0
    line = a[:, :2].copy()
    line[0, 0] = [-0.05, 0.1, 0.4, 0.5]
    line[1, 1] = [0.8, 0.2, 0.3, 0.1]
    w = np.array([0.8, 1.1])
    out = reserve.center(line, w)
    np.testing.assert_allclose(w @ out, w @ line, atol=2.0e-15)
    np.testing.assert_allclose(
        out[0, :, 0] - out[1, :, 0], line[0, :, 0] - line[1, :, 0], atol=2.0e-15
    )
    assert (out[..., 0] > 0).all()
    assert reserve._backoff(D(1)) < D(1)


def test_power_is_cell_mean_fluctuation_variance():
    a = np.ones((36, 24, 16))
    a[3, :, 0] = 1 + 0.1 * np.cos(np.arange(24) * np.pi / 3)
    v = location.characterize(a)
    assert v["peak"] == 4 and v["k4"] == pytest.approx(1)
    assert v["x_peak"] == 3 and v["z_peak"] == 0 and v["z_ends"] == 1 and v["x01"] == 0
    assert dynamics.spectrum(a)[2]["power"] == pytest.approx(0.005 / (36 * 16))
    assert effect.compare(a, 2 - a) == pytest.approx((1, -1))
    assert effect.compare(a, np.ones_like(a)) == (None, None)
