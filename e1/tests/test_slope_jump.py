"""Physical y traces of a discontinuous field and a continuous linear null."""

import numpy as np
import pytest

from gyrofluid.slope import jump, ledger


def test_jumps():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 16, 24, 8))
    h = ledger.harmonic(a)
    idx = ledger.LOW
    even = (h[..., idx] + h[..., idx + 2]) / 2
    odd = (h[..., idx + 2] - h[..., idx]) / 2
    b = even + 1j * odd / jump.F
    np.testing.assert_allclose(jump.trace_jump(a), jump.SYMBOL * b, atol=2.0e-13)
    np.testing.assert_allclose(ledger.symbol(even, odd), jump.SCALE * b, atol=2.0e-12)
    np.testing.assert_allclose(ledger.symbol(even, 1j * jump.F * even), 0, atol=2.0e-12)


def test_snapshot_swaps():
    rng = np.random.default_rng(101)
    geo = np.ones((2, 16, 8, 20))
    geo[..., 3] = 0
    phi = rng.normal(size=(2, 16, 24, 8)) * 0.02
    n = rng.normal(size=phi.shape) + 4
    with pytest.raises(AssertionError):
        jump.evaluate(n, phi, geo)  # Independent y sites violate the mean velocity constraint.
    # A periodic continuous Q1 potential has identical means on the two y sites.
    left = phi[..., ledger.LOW].copy()
    right = np.roll(left, -1, axis=2)
    phi[..., ledger.LOW] = (left + right) / 2 - (right - left) / (2 * np.sqrt(3))
    phi[..., ledger.LOW + 2] = (left + right) / 2 + (right - left) / (2 * np.sqrt(3))
    state, _, _ = jump.evaluate(n, phi, geo)
    other, _, _ = jump.evaluate(n, phi * 0.5, geo)
    records = list(jump.swaps({}, state, other))
    assert len(records) == 16
    for row in records:
        assert row["rate_rel"] == pytest.approx(0 if row["native_velocity"] else 1, abs=1.0e-12)


def test_opposite_cancellation():
    x = np.arange(128).reshape(2, 16, 4)
    x[1] = -x[0]
    np.testing.assert_allclose(jump.part(x, 2, True), 0.0)
    np.testing.assert_allclose(jump.part(x, 3, False), np.sqrt(2) * x[0])
