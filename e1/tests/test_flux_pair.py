"""The cell selector is interference between sum and difference channels."""

import numpy as np
import pytest

from gyrofluid.flux import budget, pair


def test_share_and_identity():
    a = np.full((2, 16), 1j)
    a[1] *= -2
    b = -a[::-1]
    c, d = pair.split(a)
    np.testing.assert_allclose(pair.split(pair.split(a)), a)
    assert pair.share(c, d) == pytest.approx(0.2)
    assert pair.share(c, 100 * d) < 0.5
    assert pair.share(1j * c, d) == pytest.approx(0.5)
    row = pair.comparison({}, a, b)
    assert row["model_cd_cos"] == pytest.approx(-1)
    assert row["kinetic_cd_cos"] == pytest.approx(1)
    assert row["common_error_share"] == pytest.approx(1)
    assert row["model_c_kinetic_d"] == pytest.approx(0.2)
    assert row["kinetic_c_model_d"] == pytest.approx(0.8)


def test_opposite_face_lift():
    rng = np.random.default_rng(42)
    a = rng.uniform(size=(2, 16)) + 1j
    t = np.zeros((10, 2, 16, 51), complex)
    t[:, 0, :, 8] = rng.uniform(size=(10, 16))
    t[:, 1, :, 8] = -t[:, 0, :, 8]
    t[:, 0, :, 24] = rng.uniform(size=(10, 16))
    t[..., -1] = t[..., :50].sum(-1)
    b = a + t[..., -1].sum(0)
    rows = list(pair.contributions(a, b, a, b, t))
    assert rows[8]["common_to_opposite"] == 0
    assert rows[8]["common_bias"] == 0
    for name in ("common", "opposite"):
        assert rows[-1][name + "_seed"] + sum(
            r[name + "_bias"] for r in rows[:-1]
        ) == pytest.approx(budget.fraction(b) - 0.5)
    for n in (1, 2, 5, 10):
        assert rows[-1][f"share_{n}"] == pytest.approx(budget.fraction(b) - budget.fraction(a))
