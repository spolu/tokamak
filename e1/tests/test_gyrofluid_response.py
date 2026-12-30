import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.kinetic import measure


def test_seam_prediction_species_and_grid():
    g = np.zeros((20, 36, 16))
    g[0] = 1
    g[7] = 2
    g[10] = -1
    q = np.ones((2, 4, 36, 24, 16))
    q[:, 2] = 2
    value = measure.prediction(g, q)
    # 2 C_y (H-P) + G_y P = 3. The lower-y cell gains electrons for C_y positive.
    expected = 3 * start.CS * (1 - np.cos(0.01 * (2 * np.pi / 3) / 24)) / start.STEP[1]
    np.testing.assert_allclose(value[0], -expected)
    np.testing.assert_allclose(value[1], expected)
    np.testing.assert_allclose(measure.prediction(g, q, 48) / value, 0.5, rtol=1.0e-6)


def test_seam_contrast():
    a = np.zeros((9, 3, 4, 2, 8))
    b = a.copy()
    b[0, :, 0, :, 0] = -1
    b[0, :, -1, :, 0] = 1
    b[1, :, :, 0, 0] = 2
    p = measure.dipole_rate(a, b, 0.5)
    np.testing.assert_array_equal(p[0], 2)
    np.testing.assert_array_equal(p[1], 0)
    r = measure.agreement(p, -p)
    assert r["cosine"] == pytest.approx(-1)
    assert r["relative_l2"] == 2
    assert r["scale"] == -1
    with pytest.raises(ValueError):
        measure.agreement(p, np.zeros_like(p))
