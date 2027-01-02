"""Synthetic tests of radial parity, cellwise shift projection and face lifts."""

import numpy as np
import pytest

from gyrofluid.flux import origin
from gyrofluid.slope import connection, resolve


@pytest.mark.parametrize("cells", [-25, 0, 1, 79])
def test_integer_translation(cells):
    rng = np.random.default_rng(42)
    u = rng.normal(size=(24, 4))
    np.testing.assert_allclose(
        connection.project(u, cells, cells), np.roll(u, -cells, axis=0), atol=2e-13, rtol=0.0
    )


def test_fractional_square():
    # Translating step data samples 3/4 of this cell and 1/4 of the next.
    a = np.arange(24.0)[:, None]
    b = np.roll(a, -1, axis=0)
    q = connection.project(np.repeat(a, 4, axis=1), 0.25, 0.25)
    np.testing.assert_allclose(q.mean(1, keepdims=True), 0.75 * a + 0.25 * b, atol=5.0e-14)
    np.testing.assert_allclose(
        (q[:, 2:] - q[:, :2]) / 2,
        np.repeat(np.sqrt(3) * 0.25 * 0.75 * (b - a), 2, axis=1),
        atol=5.0e-14,
    )


@pytest.mark.parametrize("edges", [(77.6, 78.82), (2.0, -3.1), (0.1, 2.1)])
def test_project_retains_zonal_polynomial(edges):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(24, 4))
    b = connection.project(a, *edges)
    np.testing.assert_allclose(
        a.reshape(24, 2, 2).mean((0, 1)), b.reshape(24, 2, 2).mean((0, 1)), atol=4e-14
    )
    assert np.linalg.norm(b) < np.linalg.norm(a)
    with pytest.raises(ValueError):
        connection.project(a[:2], *edges)


def test_periodic_map_not_a_projected_shear():
    rng = np.random.default_rng(17)
    raw = np.zeros((36, 16, 24, 8))
    nodes = rng.normal(size=(3, 24))
    for i in range(4):
        raw[:2, -1, :, 4 + i] = np.roll(nodes[(i & 1) : (i & 1) + 2], -(i >> 1), axis=1)
    values = raw @ connection.reference.HATS
    for k in ("N", "C", "P"):
        v = connection.remapped(values, k)
        np.testing.assert_allclose(v[:, 1:], values[:, 1:], atol=0.0)
        np.testing.assert_allclose(
            origin.trace(v[:, 0], 2, 1), origin.trace(values[:, 0], 2, 1), atol=1.0e-14
        )
        seam = abs(connection.jumps(v[:2, :1])).max()
        assert seam > 0.1 if k == "P" else seam < 1.0e-13


def test_facing_basis():
    u = np.zeros((2, 16, 8), complex)
    u[..., 0] = u[..., 2] = 1
    u[..., 1] = u[..., 4] = np.array([1.0, -1.0])[:, None] / np.sqrt(3)
    u[1, :, [0, 1]] *= -1
    stats = [r for key, r in resolve.radial({}, u, u) if key == "radial"]
    for r in stats:
        assert r["facing_fraction"] == pytest.approx(1.0)
        assert r["radial_cos"] == pytest.approx(1.0)
        assert r["facing_cos"] == pytest.approx(-1 if r["parity"] == "even" else 1)
