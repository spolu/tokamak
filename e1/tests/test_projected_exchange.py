import numpy as np
import pytest

from gyrofluid.projected import exchange, reference, score


def test_skew_transfer():
    geo = np.ones((2, 16, 8, 20))
    phi = np.broadcast_to(reference.BASIS[1], (2, 16, 24, 8)).copy() * 0.001
    phi[1] *= -1
    # Isolate x_common and xy_opposite: an x_opposite component would
    # also enter via the y-even diagonal derivative with differential drift.
    a, b = np.random.default_rng(42).standard_normal((2, 16, 24, 1)) * 0.1
    n = (
        2
        + a * reference.BASIS[1]
        + np.array([1.0, -1.0])[:, None, None, None] * b * reference.BASIS[4]
    )
    seed = score.polynomial(np.tile(n, (18, 1, 1, 1)))
    tables = {"exchange": []}
    exchange.instantaneous({}, geo, n, phi, seed, tables)
    row = tables["exchange"][0]
    assert row["mean_all"] == pytest.approx(0.0, abs=1.0e-11)
    assert row["x_from_xy"] != 0 and row["x_from_xy"] == pytest.approx(-row["xy_from_x"])
    assert row["mean_x"] == pytest.approx(row["x_from_xy"])
    assert row["mean_xy"] == pytest.approx(row["xy_from_x"])
    phi[0] += np.broadcast_to(reference.BASIS[4] * 0.0001, n.shape[1:])
    with pytest.raises(ValueError):
        exchange.instantaneous({}, geo, n, phi, seed, tables)


def test_same_power_units():
    seed = np.ones((2, 16, 8), complex)
    seed[1, :, 4] = -1.0
    bins = np.zeros(reference.POLYNOMIAL, complex)
    matrix = np.zeros(reference.COUPLING, complex)
    bins[1, ..., 1, 13] = -1.0
    bins[1, ..., 1, 59] = -1.0
    tables = {"joint": []}
    exchange.allocate({}, seed, bins, matrix, tables)
    for name in ("total", "penalty_x", "penalty_x01"):
        rows = [r for r in tables["joint"] if r["process"] == name and r["block"] == 1]
        assert len(rows) == 4 and all(
            r["joint"] == pytest.approx(-0.5) and r["xy"] == 0 for r in rows
        )
