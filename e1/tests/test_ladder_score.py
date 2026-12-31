import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.ladder import score


def test_central_thirds_and_gram():
    n, m, t, h = 2.0, 0.7, 1.3, 1.1
    # Raw parallel cubed and v_parallel times v_perp^2, not their centered versions.
    x = np.array(
        [
            n,
            n,
            n * m,
            n * m,
            n * (m * m + t),
            n * (m * m + t),
            2 * n * h,
            2 * n * h,
            0.0,
            n * m * (m * m + 3 * t),
            2 * n * m * h,
            n * m * (m * m + 3 * t),
            2 * n * m * h,
        ]
    )[:, None, None, None] * np.ones((1, *start.GRID))
    np.testing.assert_allclose(score.heat(x), 0.0, atol=1.0e-41)
    q = np.array(
        [n, n * m, n * (0.5 * (m * m + t) + h), n * h, n * m * (m * m + 3 * t), n * m * h]
    )[:, None, None, None]
    assert score.gram(q) == 0
    q[4] *= 10.0
    assert score.gram(q) == 1
    q = np.concatenate([q, np.zeros_like(q[:3])])
    assert score.gram(q) == 1


def test_modes_and_error():
    x = np.zeros((9, *start.GRID))
    x[0] = 1 + np.cos(2 * np.pi * 7 * np.arange(24) / 24)[:, None]
    p = score.nspec(x[0] * start.N0)
    assert p.argmax() + 1 == 7 and p[6] == pytest.approx(0.5)
    y = x.copy()
    y[0] *= 2
    ne, ni, *_ = list(score.errors(x, y, np.zeros_like(x)))
    assert ne["fluct_cosine"] == pytest.approx(1)
    assert ne["fluct_l2"] == pytest.approx(0.5)
    assert ne["fluct_vs_persistence"] == pytest.approx(0.5)
    assert ni["fluct_l2"] is None
    with pytest.raises(ValueError):
        score.unpack(x, 6)
