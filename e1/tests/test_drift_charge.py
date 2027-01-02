"""Verify the mean-field chain independently of the 3-D solver."""

import numpy as np
import pytest

from gyrofluid.drift import charge, operator
from gyrofluid.flux.reduce import field
from gyrofluid.geometric import reference
from gyrofluid.spatial import cases


def test_chain():
    rng = np.random.default_rng(42)
    edge = rng.uniform(0.25, 2, 36)
    rhs = rng.normal(size=37)
    v = charge.chain(rhs, edge)
    assert v[0] == v[-1] == 0
    np.testing.assert_allclose(-np.diff(edge * np.diff(v)), rhs[1:-1], atol=2e-13)
    with pytest.raises(ValueError):
        charge.chain(rhs, -edge)


def test_zonal_projection():
    rng = np.random.default_rng(915)
    geo = np.ones((36, 16, 8, 20))
    geo[..., 0] = rng.uniform(0.8, 2.0, (36, 16, 1))
    geo[..., 3] = 0.1
    geom = rng.uniform(0.75, 1.3, (36, 17, 3))
    geom[..., 1] *= 0.1
    rho = rng.normal(size=(36, 16, 24, 8))
    full = reference.real_corners(geo[..., 0], geom, rho, free_ends=True)
    velocity = operator.velocity(geo[:2], (field(full) @ reference.HATS)[:2])
    np.testing.assert_allclose(charge.solve(geo, geom, rho.mean(2)), velocity, atol=1.0e-13)
    by_mode = dict(charge.sources(geo, geom, rho.mean(2)))
    assert len(by_mode) == 32
    np.testing.assert_allclose(sum(by_mode.values()), velocity, atol=1.0e-13)
    for k in ("y", "xy", "yz", "xyz"):
        for band in charge.BANDS:
            np.testing.assert_allclose(by_mode[band, k], 0, atol=1.0e-13)
    y = rng.normal(size=(36, 16, 1)) * cases._basis()[2]
    np.testing.assert_allclose(charge.solve(geo, geom, y), 0.0, atol=1.0e-13)
