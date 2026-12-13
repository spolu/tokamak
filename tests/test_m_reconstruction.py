from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m_reconstruction

    return m_reconstruction


def test_references_exclude_hidden_and_future(rec):
    original = np.array([[[1.0, 2.0, 4.0], [5.0, 7.0, 9.0], [8.0, 9.0, 10.0]]])[..., None]
    hide = np.zeros_like(original, dtype=bool)
    hide[:, 0, 1] = True
    hide[:, 1, :] = True
    r = np.array([[0.0, 0.5, 2.0]])
    for change in (False, True):
        x = original.copy()
        if change:
            x[hide] = 10000
            x[:, 2] = 20000
        last = rec.last_retained(x, hide)
        interp = rec.spatial(x, hide, r, last)
        np.testing.assert_array_equal(last[0, 0, :, 0], [1.0, 0.0, 4.0])
        np.testing.assert_array_equal(interp[0, 0, :, 0], [1.0, 1.75, 4.0])
        np.testing.assert_array_equal(interp[0, 1, :, 0], [1.0, 0.0, 4.0])
    # Unlike a recovered value, a retained observation can seed the subsequent carry.
    x[:, 1, 0] = np.nan
    assert rec.last_retained(x, hide)[0, 1, 0, 0] == 1.0


def test_measurement_weights_shots_not_pixels(rec):
    stats = rec.measurement_errors(
        np.array([2.0, 0.0, 0.0, 0.0]), np.zeros(4), np.zeros(4, int), np.array([3, 5, 5, 5])
    )
    assert stats["temperature"] == {"shots": 2, "readings": 4, "rmse": 1.0}


def test_predicted_contour_and_geometric_errors(rec):
    r = np.linspace(-2, 2, 65)
    z = np.linspace(-3, 3, 65)
    rr, zz = np.meshgrid(r, z)
    field = -(rr**2 + zz**2)
    boundary = rec.loop(field, np.array([0.0, 0.0, -1.0]), r, z)
    np.testing.assert_allclose(np.linalg.norm(boundary, axis=1), 1.0, atol=0.002)
    assert rec.loop(field, np.array([1.5, 0.0, -1.0]), r, z) is None
    assert rec.loop(field, np.array([0.0, 0.0, -5.0]), r, z) is None
    assert rec.loop(field, np.array([0.0, 0.0, 0.0]), r, z) is None
    assert rec.distance(boundary, boundary[::-1]) == pytest.approx(0, abs=1e-10)
    square = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    assert rec.distance(square, square + [0.0, 0.1]) == pytest.approx(5.0)
    f, g = rec.relative_error(field[None], 1.2 * field[None], (z[1] - z[0], r[1] - r[0]))
    np.testing.assert_allclose([f, g], 0.2)


def test_outer_closed_level_set(rec):
    r = np.linspace(-2.0, 2.0, 101)
    d2 = r[:, None] ** 2 + r[None, :] ** 2
    path = rec.loop((d2 - 0.25) * (d2 - 1.0) - 0.25, np.array([0.0, 0.0, -0.25]), r, r)
    np.testing.assert_allclose(np.linalg.norm(path, axis=1), 1.0, atol=0.003)


def test_paired_shots_and_missing_contours(rec):
    ids = np.array([2, 4, 2, 2])
    values = np.array([[0.0, 1.0], [8.0, 6.0], [1.0, 2.0], [10.0, 12.0]])
    assert rec.reduce_shots(ids, values)["median"] == 4.25
    a = {k: np.ones((4, 2, 4)) for k in rec.ARMS}
    a["D"][2, 1, -1] = np.nan
    a["ridge"] = np.ones((4, 1, 4))
    a["ridge"][:, :, -1] = np.nan
    s = rec.field_summary(ids, a)
    assert s["A"]["boundary_cm_all"]["median"] is None
    assert s["C"]["boundary_cm_neural"]["origins"] == 3
    assert s["D"]["closed_fraction"] == 7 / 8
    assert s["D"]["failed_by_seed"] == [0, 1]
    assert s["D"]["axis_cm"]["origins"] == 4
