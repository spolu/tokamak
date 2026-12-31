"""Zonal voltage: topology, zero-mode reconstruction and independent flux balance."""

import numpy as np
import pytest

from gyrofluid.limiter import drop, real, voltage


def test_face_inversion_missing_mode():
    j = np.arange(16)
    a = 1.0 + 0.04 * np.sin(2 * np.pi * j / 16) + 0.09 * np.cos(2 * np.pi * 7 * j / 16)
    for value in (0.0, 0.03):
        b = a + value * (-1.0) ** j
        means = 0.5 * (b + np.roll(b, -1))
        out = drop.periodic(means[None])
        np.testing.assert_allclose(out[0, :16], a, atol=2e-15)
        np.testing.assert_allclose(out[:, 0], out[:, -1])
        np.testing.assert_allclose(out, real.face(means[None]))
        np.testing.assert_allclose(out, drop.periodic(means[None] + 0.01 * (-1.0) ** j))


@pytest.mark.parametrize("kind", voltage.KINDS)
def test_independent_assembly(kind):
    rng = np.random.default_rng(42)
    g = np.zeros((20, 36, 16))
    g[0] = 1 + 0.004 * rng.normal(size=(36, 16))
    g[14] = 1e-5 * (1 + 0.012 * rng.normal(size=(36, 16)))
    charge = rng.normal(size=(36, 24, 16, 8)) / 1000
    ref = real.real(g, charge, kind)
    actual = drop.planes(g, charge, kind)
    np.testing.assert_allclose(actual, ref, rtol=3e-11, atol=3e-12)
    np.testing.assert_array_equal(actual[[0, -1]], 0)
    np.testing.assert_array_equal(actual[12, [0, -1]], 0)
    # Open ends stay different; only the static geometry is periodic.
    assert not np.allclose(actual[13:, 0], actual[13:, -1])
    modified = charge.copy()
    modified[..., [2, 4, 6, 7]] = 0
    np.testing.assert_allclose(drop.planes(g, modified, kind), actual, atol=2e-13)
    for z in [0, 15]:
        np.testing.assert_allclose(
            voltage.cells(actual, z)[:, 0].T, [drop.values(actual, z, i) for i in [0, 1]]
        )


def test_orientation_and_alignment():
    dg = np.zeros((9, 36, 1, 16, 8))
    dg[8, ..., 0] = 1.0
    dg[8, ..., 3] = 0.25
    dg[8, ..., 5] = 0.1
    for z, sign in [(0, -1), (15, 1)]:
        delta, wall = voltage.reference(dg, z)
        np.testing.assert_allclose(delta[0], sign * np.array([30, 70]))
        np.testing.assert_allclose(wall[0], 100 + np.sqrt(3) * delta[0] / 2)
    a = np.array([0.0, -1.0, 1.0])
    b = voltage.errors(-a, a)
    assert b["wrong_sign"] == 2 and b["relative_l2"] == 2
    assert voltage.errors(a, np.zeros_like(a))["relative_l2"] is None
    with pytest.raises(ValueError):
        voltage.errors(a, a[:1])
