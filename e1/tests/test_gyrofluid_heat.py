from dataclasses import replace

import numpy as np
import pytest
from e0 import floor, moment9
from e0.physics import EV, MASS

from forecast.exports import cohort
from gyrofluid import channels, contrasts, heat, transfer


def windows():
    # Units: n/1e18, eV, Γ/1e20, kW/m². A steeper interior profile than outside.
    a = np.array(
        [[28, 180, 4, 0], [12, 165, 8, 0], [9, 160, 9, -1], [7, 161, 7, 0], [6, 162, 5, 0]], float
    )
    x = np.stack((a, a, a))
    x[1, 3, 0] = 10
    x[1, 2, 2] = -9
    x[2, 3, 0] = 9
    return heat.Window(("a", "b", "c"), np.ones(3), np.ones(3), x, np.zeros((*x.shape, 2), bool))


def test_inserted_grid_excludes_all_old_shapes():
    rows = []
    for i in range(15):
        for j in range(17):
            new = i % 2 == 1 or j % 2 == 1 or j == 8
            for p in (0.1, 0.5, 1, 5):
                rows.append(
                    {
                        "run": str(len(rows)),
                        "k": 1.1 + i * 0.05,
                        "d": (j - 8) * 0.075,
                        "p": p,
                        "original": None if new else "old",
                        "kind": "new" if new else "pilot",
                    }
                )
    data = {"dense": {"cases": rows}}
    ids = tuple(r["run"] for r in rows)
    keep = transfer.inserted(data, ids)
    assert keep.sum() == 764
    assert keep[32] and not keep[0] and not keep[-1]
    rows[32]["original"] = "old"
    with pytest.raises(ValueError, match="new coordinates"):
        transfer.inserted(data, ids)


def test_reverse_fit_does_not_read_scored_group_for_coefficients(monkeypatch):
    cases = cohort("validation")
    keys = ["target", "R", "lag", "old", "rotate"]
    label = "step/i/n/closed/fluct"

    def mock(_, source, order):
        result = {}
        for c in cases:
            a = np.eye(5)
            a[0, 1] = (c.kappa if source == "deep" else 99) * order
            result[c.sid] = {label: (keys, a @ a.T)}
        return result

    monkeypatch.setattr(transfer.scores, "load", mock)
    rows = list(transfer.motion_transfer(None))
    assert len(rows) == 32
    for row in rows:
        other = next(c.kappa for c in cases if c.group != row["held"])
        assert row["R"] == pytest.approx(other * row["order"])
    with pytest.raises(ValueError, match="Incomplete"):
        list(transfer.summarize(rows[:-1]))


def test_signed_ion_heat_and_units():
    w = windows()
    pred = w.estimate("outer", 1 / 40)
    expect = EV * 9e20 * np.array([-9 / 2 - 4, -9 + 4]) / 1000
    np.testing.assert_allclose(pred[:2], expect)
    np.testing.assert_allclose(w.estimate("edge", 0), EV * 1e17 * w.values[:, 2, 2] * 9 * 20 / 19)
    assert np.isnan(pred[2])
    assert heat.errors(w.heat, pred)["paired"] == 2
    assert heat.signs(w, w, "outer", np.ones(3, bool))["both"] == 3
    assert heat.signs(w, w, "edge", np.ones(3, bool))["both"] == 0
    assert heat.signs(w, w, "outer", np.ones(3, bool))["nonfalling_density"] == 2


def test_missing_support_is_not_zero():
    w = windows()
    w.values[0, 1, :] = np.nan
    assert np.isnan(w.estimate("center", 0)[0])
    assert np.isfinite(w.estimate("outer", 0)[0])
    w.values[1, 1, 1] = np.nan
    with pytest.raises(ValueError, match="aligned"):
        replace(w)
    with pytest.raises(ValueError, match="Unpaired"):
        w.align(replace(windows(), ids=("c", "b", "a")))


def test_noise_free_control_and_shape_split():
    train, valid = cohort("train32"), cohort("validation")
    q = np.array([c.power + c.kappa + c.delta for c in train])
    y = np.array([c.power + c.kappa + c.delta for c in valid])
    np.testing.assert_allclose(contrasts.shapes(train, valid, q)["linear"], y)
    with pytest.raises(ValueError, match="Leaked"):
        contrasts.shapes(train, train, q)


def test_exact_channels_against_native_diagnostics():
    rng = np.random.default_rng(42)
    shape = (100, 2, 24)
    ni = rng.uniform(3, 10, shape) * 1e18
    n = ni * 1.03
    n[:, 0] += 2e18
    u = rng.normal(size=shape) * 1e4
    par = rng.uniform(60, 130, shape)
    perp = rng.uniform(100, 160, shape)
    m = np.zeros((100, 8, 2, 24))
    m[:, 0] = n
    m[:, 1] = ni
    m[:, 3] = ni * u
    m[:, 5] = ni * (par * EV / MASS["ion"] + u**2)
    m[:, 7] = 2 * ni * perp * EV / MASS["ion"]
    v = rng.normal(size=(100, 24)) * 1e3
    w = np.ones(24)
    w[[0, -1]] = 0.5
    w /= w.sum()
    drift = np.full(24, 1.3)
    obs = channels.measure((n, ni, par, perp, v, drift, w), np.arange(100))
    fields = np.concatenate((m[:, :, :1], np.zeros((100, 1, 1, 24))), axis=1)
    d = moment9.diagnostics(fields, v[:, None], drift[None])
    target = floor.conductive(d["Ti"], d["Gammai"], w[None])[0] * 1e-3
    np.testing.assert_allclose(obs["total"], target, atol=1e-10)
    np.testing.assert_allclose(sum(obs["total_" + k] for k in channels.TERMS), target, atol=1e-10)


def test_prediction_independent_of_heat_label():
    w = windows()
    pred = w.estimate("outer", 1 / 40)
    w.values[:, :, -1] += 8.5
    np.testing.assert_array_equal(w.estimate("outer", 1 / 40), pred)
