import numpy as np
import pytest
from e0 import floor, moment9, reference
from e0.physics import EV, MASS

from forecast.data import GRID
from freerun import diagnostics, radial


def test_weighted_skewness_and_flux_direction():
    # Two equal-length samples with unequal binormal weights. High density rare.
    w = np.array([[0.75, 0.25]])
    n = np.array([[[1.0, 5.0]]])
    v = n - 1
    d = {"ne": n, "phi": v, "Te": 2 * n, "Ti": n, "Gammae": n * v, "Gammai": -n * v}
    q = radial.statistics(d, v, w)
    assert q["ne"][0] == 2
    assert q["ne_rel"][0] == pytest.approx(np.sqrt(3) / 2)
    assert q["phi_rel"][0] == pytest.approx(np.sqrt(3) / 4)
    assert q["ne_skew"][0] == pytest.approx(2 / np.sqrt(3))
    assert q["exb_mean"][0] == 5
    assert q["exb_turb"][0] == 3
    assert q["exb_corr"][0] == pytest.approx(1)
    assert q["exb_skew"][0] == pytest.approx(2 / np.sqrt(3))
    np.testing.assert_allclose(q["Qe"], 1.5 * EV * (50 - 4 * 5), atol=0)
    np.testing.assert_allclose(q["Qi"], -q["Qe"] / 2, atol=0)
    reverse = radial.statistics(d, -v + 20, w)
    for key in ("exb_turb", "exb_corr", "exb_skew"):
        np.testing.assert_allclose(reverse[key], -q[key])
    assert reverse["exb_mean"][0] == 35
    with pytest.raises(ValueError, match="Undefined skewness"):
        radial.moments(np.ones_like(n), w)


def test_plane_matches_frozen_e0_stencil_and_signed_transport():
    rng = np.random.default_rng(42)
    g = {
        "x": np.linspace(0, 0.12, GRID[0] + 1),
        "y": np.linspace(-0.1, 0.1, GRID[1] + 1),
        "z": np.linspace(-np.pi, np.pi, GRID[2] + 1),
        "bmag": rng.uniform(1, 2, GRID),
        "jacobgeo": rng.uniform(1, 3, GRID),
        "b_i": rng.normal(size=(3, *GRID)),
        "gij": np.broadcast_to(np.array([1, 0, 0, 1, 0, 1])[:, None, None, None], (6, *GRID)),
    }
    fields = rng.uniform(1, 2, (reference.WINDOW, 9, *GRID)).astype("f4")
    for i, species in enumerate(("elc", "ion")):
        fields[:, 4 + i] *= EV / MASS[species]
        fields[:, 6 + i] *= EV / MASS[species]
    ix, _ = reference.midplane(g["x"], g["z"])
    plane = radial.midplane(fields, g, np.arange(1, GRID[0] - 1))
    all_values = moment9.diagnostics(plane.fields, plane.exb, plane.grad_b)
    anchor = diagnostics.plane(fields, g)
    for name in all_values:
        np.testing.assert_allclose(all_values[name][:, ix - 1], anchor[name], rtol=1e-12, atol=0)
    np.testing.assert_allclose(plane.weight[ix - 1], anchor["weight"])
    with pytest.raises(ValueError, match="interior"):
        radial.midplane(fields, g, [0, 35])


def test_jackknife_recenters_every_block_and_preserves_invalid_temperatures():
    rng = np.random.default_rng(81)
    x = rng.uniform(1, 2, (100, 9, 1, 24))
    v = rng.normal(size=(100, 1, 24))
    for i, species in enumerate(("elc", "ion")):
        x[:, 4 + i] *= EV / MASS[species]
        x[:, 6 + i] *= EV / MASS[species]
    x[0, 6, 0, 5] *= -1
    x[:20, 0] += 3
    p = radial.Plane(x, v, np.zeros((1, 24)), np.full((1, 24), 1 / 24))
    est, se, flags, bad = radial.window(p)
    np.testing.assert_array_equal(bad[:, 0], [0, 0, 0, 0, 1, 0])
    assert set(est) == set(se) == set(flags)
    estimates = []
    for i in range(5):
        keep = np.arange(100) // floor.BLOCK != i
        n, u = x[keep, 0], v[keep]
        estimates.append((n * u).mean() - n.mean() * u.mean())
    np.testing.assert_allclose(se["exb_turb"], 2 * np.std(estimates))
    x[0, 0, 0, 1] = 0
    with pytest.raises(ValueError, match="nonpositive"):
        radial.window(p)
