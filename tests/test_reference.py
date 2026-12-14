import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from e0.physics import drift
from e0.reference import (
    forecast_targets,
    last_pair,
    midplane,
    moments_for_persistence,
    plane,
    reference_revision,
)


def test_window_support():
    frame = np.arange(501)
    clock = frame * 2e-6 + 1e-9 * np.sin(frame)
    sl = last_pair(frame, clock)
    assert_array_equal(frame[sl], np.arange(301, 501))
    for i in [370, 412, 498]:
        with pytest.raises(ValueError):
            last_pair(np.delete(frame, i), np.delete(clock, i))
    with pytest.raises(ValueError):
        last_pair(frame, clock * 1.1)
    with pytest.raises(ValueError):
        last_pair(frame[:199], clock[:199])


def test_reference_must_not_straddle_switch():
    frame = np.arange(501)
    old, new = "75c25360e3de", "6362e2a19fa5"
    assert reference_revision([old] * 301 + [new] * 200, frame) == new
    for r in ([old] * 302 + [new] * 199, [new] * 500, ["unknown"] * 501):
        with pytest.raises(ValueError):
            reference_revision(r, frame)


def test_raw_persistence():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(11, 9, 3, 4, 5)).astype("f4")
    ids = np.arange(len(x))
    ids[4:] += 1
    truth = x.astype("f8")
    dims = (0, 2, 3, 4)
    for batch in (1, 3, 4, 11):
        a = moments_for_persistence(x, ids, batch, revisions=["a"] * 3 + ["b"] * 8)
        assert a["revision_switch_cells"] == 60
        assert_allclose(
            a["revision_switch_delta_squared"], ((truth[3] - truth[2]) ** 2).sum(axis=(1, 2, 3))
        )
        assert a["cell_count"] == 11 * 60 and a["transition_cells"] == 9 * 60
        assert_allclose(a["total"], truth.sum(axis=dims))
        assert_allclose(a["squares"], (truth**2).sum(axis=dims))
        assert_allclose(
            a["delta_squared"], (np.diff(truth, axis=0)[np.diff(ids) == 1] ** 2).sum(axis=dims)
        )


def test_eligible_persistence_across_batches():
    f = np.r_[np.arange(12), np.arange(13, 25)]
    # Targets 8..11 then 21..24. Input history must start after a gap.
    assert_array_equal(f[1:][forecast_targets(f)], [8, 9, 10, 11, 21, 22, 23, 24])
    assert not forecast_targets(np.arange(8)).any()
    with pytest.raises(ValueError):
        forecast_targets([0, 2, 2])
    x = np.arange(len(f) * 9, dtype=float).reshape(len(f), 9, 1, 1, 1) ** 2
    expected = [i for i in range(8, len(f)) if np.all(np.diff(f[i - 8 : i + 1]) == 1)]
    for batch in (1, 5, 8, 24):
        result = moments_for_persistence(x, f, batch=batch)
        assert result["forecast_origins"] == result["forecast_cells"] == 8
        assert_allclose(
            result["forecast_delta_squared"], sum((x[i] - x[i - 1]) ** 2 for i in expected).ravel()
        )


def test_persistence_influence_does_not_change_score():
    f = np.r_[np.arange(12), np.arange(13, 25)]
    x = np.arange(len(f) * 9 * 3, dtype=float).reshape(len(f), 9, 3, 1, 1) + 1
    x[:, 2:4] *= -1  # Negative flow is not a positivity failure.
    x[9, 4, 0] = -1e8
    x[10, 0, 0] = 0
    x[12, 1, 1] = -2  # Right after gap, no eligible endpoint.
    x[20, 7, 2] = -1
    mask = forecast_targets(f)
    q = np.diff(x, axis=0)[mask] ** 2
    indices = np.flatnonzero(mask) + 1
    flagged = np.zeros((len(q), 3), dtype=bool)
    flagged[np.isin(indices, [9, 10, 11]), 0] = True
    flagged[np.isin(indices, [20, 21]), 2] = True
    for batch in (1, 5, 8, 24):
        r = moments_for_persistence(x, f, batch=batch)
        assert_array_equal(r["nonpositive"], [1, 1, 1, 0, 0, 1])
        assert r["flagged_cells"] == 5
        assert_allclose(r["forecast_delta_squared"], q.sum(axis=(0, 2, 3, 4)))
        assert_allclose(r["flagged_delta_squared"], np.moveaxis(q, 1, -1)[flagged].sum(axis=(0, 1, 2)))
        assert_allclose(
            r["forecast_top10_squared"],
            np.sort(q.transpose(1, 0, 2, 3, 4).reshape(9, -1))[:, -10:].sum(axis=1),
        )


def test_midplane_round_trip():
    shape = (36, 24, 16)
    rng = np.random.default_rng(5)
    x = np.linspace(0, 0.12, 37)
    y = np.linspace(-0.09, 0.09, 25)
    z = np.linspace(-np.pi, np.pi, 17)
    ix, iz = midplane(x, z)
    assert_array_equal(ix, [5, 12, 26])
    assert iz == 8
    b = 1 + rng.random(shape)
    jac = 1 + rng.random(shape)
    cov = rng.normal(size=(3, *shape))
    g = np.zeros((6, *shape))
    g[0] = g[3] = g[5] = 1
    geo = {"x": x, "y": y, "z": z, "b_i": cov, "gij": g, "bmag": b, "jacobgeo": jac}
    core = rng.normal(size=(7, 9, *shape))
    core[:, :2] += 5
    obs = drift(core, cov, b, jac, y[1] - y[0], z[1] - z[0])
    labels = [(k, 0, "") for k in obs]
    result = plane(core, np.stack(list(obs.values()), axis=1), labels, geo, ix, iz)
    assert result["velocity"].shape == (7, 3, 24, 3)
    assert_allclose(result["weight"].sum(axis=-1), 1)
    assert_allclose(np.array(result["check_rmse_rms_max"])[:, 0], 0, atol=1e-11)
    assert_allclose(result["ne"], core[:, 0, :, :, iz][:, ix, :])
    assert_allclose(result["Gammai"], obs["ion_Gamma"][..., iz][:, ix, :])
    assert_allclose(result["Te"], ((core[:, 4] + 2 * core[:, 6]) / 3)[..., iz][:, ix, :])
    # Pure binormal potential gradient for B along +z gives negative radial velocity.
    geo["b_i"][:] = 0
    geo["b_i"][2] = 1
    geo["jacobgeo"][:] = 1
    geo["bmag"][:] = 1
    core[:, 8] = y[None, :-1, None]
    result = plane(core, np.stack(list(obs.values()), axis=1), labels, geo, ix, iz)
    assert_allclose(result["velocity"][..., 0], -1)
    assert_allclose(result["velocity"][..., 1:], 0, atol=1e-14)
