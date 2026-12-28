"""E10-C8-T: signed phase, pressure algebra, long-wavelength and receipt invariants."""

import io

import numpy as np
import pytest

from e10 import c8_dispersion as t
from e10 import c8_drift as d
from e10 import c8_drift_fit as fit
from e10 import c8_scan_inputs as src
from e10.c8_values import Grid


def test_density_signs_and_same_mode_shift():
    dy = np.array([0.6, -1.3, 0.1])
    rng = np.random.default_rng(42)
    a = rng.normal(size=(1, 1, 18, 12, 3)) + 1j * rng.normal(size=(1, 1, 18, 12, 3))
    b = d.shift(a, dy[None, None, None])
    c = t.cross(a, b)
    steps = np.broadcast_to(dy[None, None, None, :, None], (1, 1, 18, 3, 5))
    np.testing.assert_allclose(t.mode_errors(c, steps), 0, atol=1e-13)
    assert t.mode_errors(c, -steps).sum() > 0
    z, w = fit.cross(a, b)
    np.testing.assert_allclose(c.sum(-2), z)
    np.testing.assert_allclose(abs(c).sum(-2), w)


def test_native_pressure_split_and_dispersion():
    a = np.ones((9, 36, 24, 16))
    a[:2] *= 1e19 * (36 - np.arange(36)[:, None, None])
    a[6] = a[0] * 2 * t.EV * 30 / t.MASS["elc"]
    a[7] = a[1] * 2 * t.EV * 50 / t.MASS["ion"]
    ones = np.ones_like(a[0])
    grid = Grid(0.01, 0.01, 1, ones, ones, np.array([ones, 0 * ones, ones]))
    v, _ = d.profiles(a, grid)
    h = t.terms(a, grid, ones, v)
    np.testing.assert_allclose(h["split"][0], v[1])
    np.testing.assert_allclose(h["split"][1], 0, atol=1e-13)
    np.testing.assert_allclose(h["ratio"], 5 / 3)
    np.testing.assert_allclose(h["thermal"][2], h["thermal"][3], atol=1e-14)
    np.testing.assert_allclose(h["scale"][0, ..., -1], 25 * h["scale"][0, ..., 0])
    assert np.all(h["thermal"] > 0) and np.all(h["thermal"][0] < v[1, :6, :, None])
    a[6, 8] *= -1
    with pytest.raises(ValueError, match="temperature"):
        t.terms(a, grid, ones, d.profiles(a, grid)[0])


def test_gyroaverage_limits():
    np.testing.assert_allclose(t.warm(2, 1, 0.3, 0), 2)
    np.testing.assert_allclose(t.warm(2, 0, 1e-6, 1e-6), 1, rtol=2e-6)
    assert np.isfinite(t.warm(2, 1, 0.3, 1000))


def test_separate_native_density_rounding():
    x = np.array([3.1343019309987267e19, 0.0, -0.003], dtype="<f4")
    y = x.copy()
    y[0] = 3.134301711096401e19
    assert src.compare_density(x, y) == 1
    assert src.compare_density(y, y) == 0
    y[0] = np.nextafter(y[0], np.float32(0))
    with pytest.raises(ValueError, match="one ULP"):
        src.compare_density(x, y)
    with pytest.raises(ValueError, match="support"):
        src.compare_density(x, x.astype(float))


def test_cache_support_and_header():
    a, positions = src.times(777, 502)
    np.testing.assert_array_equal(positions[0, [0, -1]], [589, 769])
    np.testing.assert_array_equal(positions[1, [0, -1]], [314, 494])
    assert len(a) == 114 and src.times(777, 777)[0].size == 57
    data = np.arange(35, dtype="<f4").reshape(5, 7)
    f = io.BytesIO()
    np.save(f, data)
    np.testing.assert_array_equal(src.decode(f.getvalue(), data.shape), data)
    for wrong in (f.getvalue()[:-1], f.getvalue() + b"x"):
        with pytest.raises(ValueError):
            src.decode(wrong, data.shape)
    with pytest.raises(ValueError):
        src.decode(f.getvalue(), (7, 5))
