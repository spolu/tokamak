import numpy as np

from gyrofluid import onset


def test_spectrum_weighting_and_nyquist():
    y = np.arange(24)
    perturbation = np.cos(2 * np.pi * y * 7 / 24)
    a = np.ones((3, 36, 24, 16))
    a[1, 0] += perturbation[:, None]
    a[1, 12] += perturbation[:, None]
    a[2, 35] += (-1.0) ** y[:, None]
    p = onset.power(a)
    w = np.ones((36, 16))
    w[:2] = 3
    assert onset.describe(p[0], w)["mode"] is None
    d = onset.describe(p[1], w)
    assert d["mode"] == 7 and d["mode_share"] == 1
    np.testing.assert_allclose([d["two"], d["two_J"]], [0.5, 0.75])
    np.testing.assert_allclose(p[1, 0].sum(axis=0), 0.5)
    np.testing.assert_allclose(p[2, 35, -1], 1.0)
    assert onset.describe(p[2], w)["mode"] == 12


def test_strict_threshold_and_absent_crossing():
    x = np.arange(4, dtype=float)
    assert onset.first(x, 1) == 2
    assert onset.first(x, 3) is None
