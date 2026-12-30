import numpy as np
import pytest

from gyrofluid.kinetic import bias


@pytest.mark.parametrize("ny", [24, 48])
def test_one_sided_pair(ny):
    prediction = bias.dipole(ny)
    assert np.argmax(prediction) + 1 == ny // 2 - 1
    assert prediction[-1] == pytest.approx(2 / ny)
    rng = np.random.default_rng(42)
    a = np.ones((36, ny, 16))
    d = rng.normal(size=(36, 16)) * 0.001
    a[:, 0] += d
    a[:, -1] -= d
    for shift in (0, 5):
        actual = bias.projection(bias.observed(np.roll(a, shift, axis=1)))[0]
        np.testing.assert_allclose(actual, prediction, rtol=1.0e-11)


def test_cell_rounding_bound():
    a = 1.0 + 1.0e-5 * np.random.default_rng(66).normal(size=(36, 24, 16))
    q = a.astype(np.float32)
    err = 0.5 * np.sqrt(np.mean(np.spacing(q).astype(float) ** 2))
    raw = bias.projection(bias.observed(a))[0]
    p = bias.observed(q.astype(float))
    _, lo, hi = bias.projection(p, err)
    assert np.all((lo <= raw) & (raw <= hi))
    with pytest.raises(ValueError):
        bias.projection(p, np.sqrt(p.sum()))
