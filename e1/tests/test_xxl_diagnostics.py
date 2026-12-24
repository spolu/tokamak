"""Retrospective losses preserve signs, support and the frozen validity semantics."""

import numpy as np
import pytest
from e0 import moment9
from e0.physics import EV, MASS
from results.E5.losses import analyze

import xxl_diagnostics as diag
from freerun.radial import Plane


def rings():
    y = np.arange(24) * np.pi / 12
    x = np.cos(y) + 0.4 * np.sin(5 * y) + 0.2 * np.cos(12 * y)
    f = np.broadcast_to(x, (4, 9, 3, 24)).copy()
    w = np.full((3, 24), 1 / 24)
    return Plane(f, f[:, 0], np.zeros_like(w), w)


def test_sign_and_power():
    a = rings()
    b = Plane(a.fields * 2, -a.exb, a.grad_b, a.weight)
    p, f, q, g, extra = diag.prefix(b, a, 4)
    np.testing.assert_allclose(extra["rho"], -1)
    np.testing.assert_allclose(extra["ref_rho"], 1)
    losses = diag.statistical_losses(p[:3], f, q[:3], g, g)
    assert losses["power"] == pytest.approx(np.log(4) ** 2)
    assert losses["flux"] == pytest.approx(9)
    assert diag.instantaneous(b, a, g)["flux"] == pytest.approx(9)
    with pytest.raises(ValueError):
        diag.statistics(a, 5)
    with pytest.raises(ValueError):
        diag.statistical_losses(p[:3], f, q[:3], g, np.zeros(3))
    with pytest.raises(ValueError):
        diag.statistical_losses(p[:3], f, q[:3], g, [1, 1, np.nan])
    with pytest.raises(ValueError):
        diag.primitives({"power": None})


def test_shift_and_one_sided_spectral_energy():
    a = rings()
    a.fields[:] += np.arange(4)[:, None, None, None]
    modes = diag.bands(a, 4)
    np.testing.assert_allclose(modes[0], 0.5)
    np.testing.assert_allclose(modes[1], 0.4**2 / 2 + 0.2**2)
    np.testing.assert_allclose(modes.sum(0)[0], a.fields[:, 0].var(-1).mean(0))
    p, f, _ = diag.statistics(a, 4)
    np.testing.assert_allclose(p[0], 0.62 + 1.25)
    np.testing.assert_allclose(f, p[0])
    assert diag.instantaneous(a, a, np.ones(3)) == {"power": 0, "flux": 0}


def test_scale_training_support():
    x = np.arange(24, dtype=float)
    row = {
        "ix": np.array(diag.SITES),
        "moment9": np.broadcast_to(x, (200, 9, 3, 24)),
        "exb_x": np.broadcast_to(-x, (200, 3, 24)).copy(),
        "weight": np.full((3, 24), 1 / 24),
    }
    row["exb_x"][100:] = 0
    np.testing.assert_allclose(diag.training_flux_scale([row] * 220), np.var(x))
    with pytest.raises(ValueError):
        diag.training_flux_scale([row] * 219)


def test_density_and_temperature_support_and_no_repair():
    x = np.ones((1, 9, 1, 4, 1), float)
    x[:, 2:4] = 0
    x[0, 0, 0, 0, 0] = -1
    x[:, 4] = -3 * EV / MASS["elc"]
    x[:, 7] = -14 * EV / MASS["ion"]
    x[0, 4, 0, 3, 0] = 0
    copy = x.copy()
    bad = moment9.nonpositive(x)
    par_e, par_i, perp_e, perp_i = diag.severity(x, bad)
    np.testing.assert_allclose(par_e, [3, 3, 0])
    np.testing.assert_allclose(perp_i, [7] * 4)
    assert not len(perp_e) and not len(par_i)
    assert diag.amplitude_test(x)[diag.AMPLITUDES.index(1.0)] == [1, 3, 0]
    assert diag.amplitude_test(x)[0] == [0, 4, 0]
    assert diag.tails([[par_e, par_i, perp_e, perp_i]] * 4, runs=4)[0]["at_least"] == [8, 0, 0]
    with pytest.raises(ValueError):
        diag.tails([[par_e, par_i, perp_e, perp_i]] * 4)
    np.testing.assert_array_equal(x, copy)


def test_loss_is_mean_of_squares_and_not_square_of_mean():
    p = np.ones((3, 3))
    f = np.ones(3)
    a = diag.statistical_losses(p, f, p * 2, f * 0, f)
    b = diag.statistical_losses(p, -f, p / 2, f * 0, f)
    row = analyze.losses([a, b])
    assert row["power"] == pytest.approx(np.log(2) ** 2)
    assert row["flux"] == 1 and row["signed_12"] == 0
    with pytest.raises(ValueError):
        analyze.checkpoints({}, [], np.ones(6))
    with pytest.raises(ValueError):
        diag.statistical_losses(p, f, p * 0, f, f)


def test_published_invariants():
    rows = analyze.read(analyze.ROOT / "checkpoints.csv")
    assert [int(r["targets"]) for r in rows] == list(range(40000, 1600001, 40000))
    assert sum(int(r["rescored_native"]) for r in rows) == 12
    assert all(int(r["runs"]) == 16 for r in rows)
    for r in rows:
        assert float(r["correction"]) == pytest.approx(
            float(r["electron"]) + float(r["ion"]), abs=1e-18
        )
        for key, labels in (("power", diag.SIGNALS), ("flux", diag.SITES)):
            assert float(r[key]) == pytest.approx(np.mean([float(r[f"{key}_{s}"]) for s in labels]))
    summary = analyze.read(analyze.ROOT / "overview.csv")
    for group in summary:
        for filename, n in (("time.csv", 100), ("radius.csv", 36)):
            data = [
                r for r in analyze.read(analyze.ROOT / filename) if r["group"] == group["group"]
            ]
            assert len(data) == n
            for key in diag.VIOLATIONS:
                assert np.mean([float(r[key]) for r in data]) == pytest.approx(
                    int(group[key]) / int(group["samples"])
                )
