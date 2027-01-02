"""Verify projection against explicit three-dimensional element assembly."""

import numpy as np

from gyrofluid.geometric.reference import HATS
from gyrofluid.mixing import reference, visible
from gyrofluid.projected.reference import BASIS


def test_minimum_residual():
    rng = np.random.default_rng(550)
    geo = rng.uniform(0.25, 2.0, (2, 16, 8, 20))
    u = rng.normal(size=(2, 16, 8)) + 1j * rng.normal(size=(2, 16, 8))
    direct, rest = visible.split(geo, u)
    a = visible.check(geo, u)
    assert 0 < a["direct_fraction"] < 1 and a["load_residual"] < 1.0e-14
    np.testing.assert_allclose(visible.split(geo, direct)[0], direct, atol=2.0e-15)
    np.testing.assert_allclose(visible.split(geo, rest)[0], 0.0, atol=2.0e-15)
    j = geo[..., 0]
    # Minimize over the four per-plane face directions by dense least squares.
    for z in range(16):
        basis = []
        for i in range(4):
            q = np.zeros((16, 4))
            q[z, i] = 1
            v = reference.lift(geo, q) @ BASIS
            basis.append((np.sqrt(j[:, z]) * v[:, z]).ravel())
        mat = np.array(basis).T
        rhs = (np.sqrt(j[:, z]) * u[:, z]).ravel()
        p = np.linalg.lstsq(mat, rhs, rcond=None)[0]
        np.testing.assert_allclose(mat @ p, (np.sqrt(j[:, z]) * direct[:, z]).ravel(), atol=4.0e-15)


def test_complex_source_cancels():
    rng = np.random.default_rng(1024)
    geo = rng.uniform(0.25, 2.0, (2, 16, 8, 20))
    q = rng.normal(size=(16, 4)) + 1j * rng.normal(size=(16, 4))
    h = reference.lift(geo, q) @ BASIS
    load = (geo[..., 0] * h) @ HATS.T / 8
    assert np.linalg.norm(load[0, :, 1::2]) > 1
    np.testing.assert_allclose(load[0, :, 1::2] + load[1, :, ::2], 0.0, atol=5.0e-13)
    np.testing.assert_allclose(load[0, :, ::2], 0.0, atol=5.0e-13)
    np.testing.assert_allclose(load[1, :, 1::2], 0.0, atol=5.0e-13)
