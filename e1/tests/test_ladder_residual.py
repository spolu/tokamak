import numpy as np
import pytest
from e0.physics import EV, MASS

from gyrofluid import balance
from gyrofluid.ladder import residual


def test_residual_cosine_removes_shared_columns():
    # Most apparent agreement comes from the same bulk term. Remaining parts oppose.
    q, candidate, r, bulk = np.array([[1, 0, 3], [-2, 1, 3], [0, 1, 1], [0, 0, 1]], dtype=float)
    x = np.stack((q, candidate, r, bulk))
    metrics = residual.compare(x @ x.T)
    assert metrics == pytest.approx(
        {
            "cosine": 7 / np.sqrt(140),
            "relative_norm": np.sqrt(1.4),
            "error_ratio": 1,
            "partial_cosine": -1,
        }
    )


def test_residual_transport_and_label_isolation():
    grid = np.ones((36, 24, 16))
    chart = balance.Chart(
        {
            "jacobgeo": grid,
            "bmag": grid * 2,
            "b_i": np.stack((0 * grid, 0 * grid, grid)),
            "x": np.linspace(0, 0.12, 37),
            "y": np.linspace(0, 0.18426927174562848, 25),
            "z": np.linspace(-np.pi, np.pi, 17),
        },
        4,
    )
    # Five rows: unused padding, past, two scored origins, future.
    data = np.zeros((5, 13, *grid.shape))
    data[:, :2] = 1e19
    speed = np.array([0, 1, 3, 5, 0])[:, None, None, None] * chart.step[1] / balance.DT
    data[:, 8] = 2 * speed * chart.step[0] * np.arange(36)[:, None, None]
    y = np.sin(np.arange(24) * np.pi / 12)[:, None]
    z = np.arange(16) * chart.step[2]
    for s, name in enumerate(("elc", "ion")):
        scale = 2 * EV / MASS[name]
        data[:, 6 + s] = scale * 1e19 * (50 + y * z)
        amp = (s + 1) * np.arange(5)[:, None, None, None]
        data[:, 10 + 2 * s] = amp * y * z * scale / 1e30
    out = dict(residual.columns(data, chart))
    # The future state and all M3 labels must be irrelevant to the correction.
    data[-1, :9] *= 2
    data[:, 9:] = 0
    changed = dict(residual.columns(data, chart))
    for s, tag in enumerate(("e", "i")):
        x = out[tag]
        for k in ("rotate", "R", "lag", "old", "gradient", "bulk"):
            np.testing.assert_array_equal(x[k], changed[tag][k])
        np.testing.assert_array_equal(changed[tag]["Q"], 0)
        for j, (now, both) in enumerate(((3, 4), (5, 8))):
            base = -(s + 1) * balance.DT * grid * y / 2
            np.testing.assert_allclose(x["Q"][j], (j + 2) * np.roll(base, now, 1), atol=1e-18)
            np.testing.assert_allclose(
                x["persist"][j], (j + 1) * np.roll(base, both, 1), atol=1e-18
            )
