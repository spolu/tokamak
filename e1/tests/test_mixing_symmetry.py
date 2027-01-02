"""Symmetry and transfer checks on synthetic signed fields and velocity-density products."""

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.mixing import even, load, shear


def test_cusp_and_quadratic():
    k = 2 * np.pi * np.arange(24) / 24
    c = np.zeros((36, 16, 24))
    for p in (1, 2):

        def pair(x, p=p):
            return even.signals(x * np.cos(4 * k) + x**p + c, -x * np.cos(4 * k) + x**p + c, c)

        a, s = pair(0.5)
        b, _ = pair(0.25)
        assert s["mean_share"] == pytest.approx(1.0)
        assert even.scaling(a, b)["exponent"] == pytest.approx(p)


def test_two_drift_factors():
    rng = np.random.default_rng(59)
    geo = rng.uniform(0.25, 1.3, (2, 16, 8, 20))
    geo[..., 0] = geo[:, :, (np.arange(8) & ~2), 0]
    amp = np.sqrt(3) * (1 - np.cos(load.THETA)) / start.STEP[1]
    even_symbol = -1j * np.sin(load.THETA) / start.STEP[1]
    for v, n in np.ndindex(2, 2):
        mat = np.zeros((16, 2, 8, 2, 8), complex)
        for i, k in np.ndindex(2, 2):
            out = (v ^ n) + 2 * (i ^ k)
            data = rng.normal(size=16) + 1j * rng.normal(size=16)
            for mode, f in [(load.EVEN[out], even_symbol), ((2, 4, 6, 7)[out], amp)]:
                mat[:, v ^ n, mode, 1 - n, load.EVEN[n + 2 * k]] = f * data
        values = shear.split(geo, mat)
        np.testing.assert_allclose(values[:, 2 * v + n], load.advection(geo, mat)[0], atol=2.0e-12)
        assert np.linalg.norm(values) > 1.0 and not np.delete(values, 2 * v + n, axis=1).any()
