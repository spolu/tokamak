from pathlib import Path

import numpy as np
import pytest


def test_ridge_reference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m_linear as linear

    rng = np.random.default_rng(16)
    x = rng.normal(size=(80, 4))
    x[::3, 1] = np.nan
    x[:, 2] = np.nan
    y = rng.normal(size=(80, 3)) + np.array([2.0, -3.0, 0.0])
    xx, xy = linear.moments(x, y)
    mean, weights = linear.references(xx, xy)
    np.testing.assert_allclose(mean, y.mean(0))
    design = linear.features(x)
    penalty = np.sqrt(len(x) * linear.PENALTY) * np.eye(design.shape[1])[:-1]
    expected = np.linalg.lstsq(
        np.vstack([design, penalty]), np.vstack([y, np.zeros((8, 3))]), rcond=None
    )[0]
    np.testing.assert_allclose(weights, expected, atol=1e-10)
    np.testing.assert_allclose((design @ weights).mean(0), mean)
    assert np.isfinite(linear.features(np.full((1, 4), np.nan)) @ weights).all()
    y[0, 0] = np.nan
    with pytest.raises(ValueError, match="labels"):
        linear.moments(x, y)
