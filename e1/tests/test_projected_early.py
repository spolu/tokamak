import numpy as np
import pytest

from gyrofluid.projected import early, reference
from gyrofluid.projected.reference import BASIS


def test_density_locality():
    rng = np.random.default_rng(42)
    geo = np.ones((3, 16, 8, 20))
    n = 2 + rng.random((3, 16, 24, 8))
    phi = rng.random(n.shape)
    base = early.actions(geo, n, phi)
    m = n.copy()
    m[2] += 1.0
    delta = early.actions(geo, m, phi) - base
    assert np.linalg.norm(delta[..., 2]) > 1
    assert not delta[..., [0, 1, 3]].any()
    np.testing.assert_allclose(
        early.actions(geo, n, phi.mean(2, keepdims=True).repeat(24, 2)), 0, atol=1.0e-10
    )
    np.testing.assert_allclose(
        early.actions(geo, n - n.mean(2, keepdims=True), phi), 0, atol=1.0e-10
    )


def test_power_and_rates():
    seed = np.ones((2, 16, 8), complex)
    seed[1, :, 4] = -1.0
    bins = np.zeros(reference.POLYNOMIAL, complex)
    bins[0, ..., 59] = 100
    bins[1, ..., 35] = -seed * (1 + 0.5j)
    bins[1, ..., 59] = bins[1, ..., 35]
    t = {"early": [], "progress": []}
    early.history({}, seed, bins, t)
    step = next(r for r in t["early"] if r["tick"] == 1 and r["group"] == "parallel")
    assert step["power"] == pytest.approx(-0.75)
    assert step["real"] == pytest.approx(-1)
    assert step["imag"] == pytest.approx(-0.5)
    assert step["perp"] == pytest.approx(0.0)
    assert all(r["power"] is None for r in t["early"] if r["tick"] == 0)
    assert all(r["power"] == 0.0 for r in t["early"] if r["tick"] > 1)
    assert early.combined(np.stack([seed, -seed], -1))[1] == 0.0
    assert early.combined(np.stack([seed, seed], -1))[1] == pytest.approx(1.0)


def test_trace_volumes():
    geo = np.ones((3, 16, 8, 20))
    n = np.ones((3, 16, 24, 8))
    y = np.arange(24)
    phi = np.sin(2 * np.pi * y[None, None, :, None] * 11 / 24) * BASIS[2]
    signal = early.actions(geo, n, np.broadcast_to(phi, n.shape))
    assert np.linalg.norm(signal[..., 0]) > 1.0
    assert np.linalg.norm(signal[..., 1]) > 1.0
    assert np.linalg.norm(signal[..., 2]) > 1.0
    assert np.linalg.norm(signal[..., 3]) < 1.0e-9
