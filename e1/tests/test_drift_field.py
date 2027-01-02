"""Swap and recover the even and odd density polynomials separately."""

import numpy as np

from gyrofluid.drift import field, operator


def test_basis_swap():
    rng = np.random.default_rng(42)
    n = rng.normal(size=(2, 16, 24, 8))
    k = rng.normal(size=n.shape)
    m = field.substitutions(n, k)
    values = {s: field.coefficients(a) for s, a in m.items()}
    for part, i in [("even", 0), ("odd", 1)]:
        np.testing.assert_allclose(values[part][..., i], values["kinetic"][..., i], atol=2.0e-15)
        np.testing.assert_allclose(
            values[part][..., 1 - i], values["model"][..., 1 - i], atol=2.0e-15
        )


def test_pure_odd_derivative():
    sign = np.where(np.arange(8) & 2, 1, -1)
    n = np.cos(operator.THETA * np.arange(24))[:, None] * sign
    n = np.broadcast_to(n, (2, 16, 24, 8)).copy()
    f = field.coefficients(n)
    np.testing.assert_allclose(f[..., 0], 0, atol=1.0e-14)
    np.testing.assert_allclose(f[..., 1], 1 / np.sqrt(2), atol=1.0e-14)
    rates = operator.coefficients(np.ones((2, 16, 8)), n)
    assert not rates[..., [0, 2, 3]].any()
    assert np.all(rates[..., 1].real < 0)
