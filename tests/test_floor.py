import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from e0 import floor as f
from e0.manifest import PILOT, PIN
from e0.physics import EV


def toy(i):
    rng = np.random.default_rng(i)
    x = rng.normal(size=(100, 3, 24))
    x = np.concatenate([x, x])
    dx = x.copy()
    dx[100:] += i
    data = {
        "Te": 20 + dx,
        "Ti": 30 + x,
        "phi": x,
        "ne": (12 + x) * 1e18,
        "ni": (12 + x) * 1e18,
        "velocity": np.stack((x, x * 0.2, x * 0.1), axis=-1),
        "dy_m": 0.01,
        "weight": np.ones((3, 24)) / 24,
        "x_m": np.array([0.017, 0.04, 0.087]),
        "frame": np.arange(200),
        "cell_count": 200 + i,
        "forecast_cells": 192 + i,
        "forecast_origins": 192 + i,
        "total": np.zeros(9),
        "squares": np.full(9, (200 + i) * 4.0),
        "forecast_delta_squared": np.full(9, (192 + i) * 4.0 * i),
        "reference_revision": "6362e2a19fa5",
        "time_s": np.arange(200) * 2e-6,
    }
    for tag, sign in [("e", 1), ("i", -1)]:
        data["Tpar" + tag] = data["T" + tag] + x
        data["Tperp" + tag] = data["T" + tag] - x / 2
        gamma = (sign * x + 5) * 1e19
        data["Gamma" + tag] = gamma
        data["thermal" + tag] = 1.5 * EV * data["T" + tag] * gamma
    return data


def test_covariance_sign_and_offsets():
    temp = np.array([[4.0, 7.0], [5.0, 8.0]])
    gamma = np.array([[-1.0, 2.0], [3.0, -4.0]]) * 1e19
    weight = np.array([0.25, 0.75])
    w = np.tile(weight, 2) / 2
    ref = np.cov(temp.ravel(), gamma.ravel(), aweights=w, ddof=0)[0, 1] * 1.5 * EV
    assert_allclose(f.conductive(temp + 100, gamma + 1e19, weight), ref)
    assert_allclose(f.conductive(temp, -gamma, weight), -ref)
    assert f.distance(-5.0, 5.0) == 10


@pytest.mark.parametrize("shape,axis", [((100, 24, 3), 0), ((99, 25, 3), 1), ((100, 24, 3), 1)])
def test_power(shape, axis):
    v = np.random.default_rng(42).normal(size=shape)
    power = f.spectrum(v, axis)
    assert len(power) == shape[axis] // 2
    assert_allclose(power.sum(), np.var(v, axis=axis).sum(axis=-1).mean())


def test_time_space_and_quality():
    assert f.crossing([1.0, 0.75, 0.25], 2) == 3
    assert f.crossing([1.0, 0.75, 0.51], 2) is None
    assert f.scales(np.zeros((100, 24)), 0.1) == (None, None)
    x = np.arange(100)
    q = f.block_check(x)
    assert q["drift_flag"] and q["under_sampled"] and q["block_se"] is None
    t = np.arange(100)[:, None]
    y = np.arange(24)
    tau, length = f.scales(np.cos(np.pi * t / 6 + np.pi * y / 6), 0.01)
    assert_allclose([tau, length], [4.0, 0.02])


def test_train8_reference(tmp_path):
    paths = []
    for i, sid in enumerate(PILOT):
        path = tmp_path / (sid + ".npz")
        paths.append(path)
        np.savez(path, id=sid, manifest=PIN, report_hash="f" * 64, **toy(i))
    result = f.floor(paths)
    json.dumps(result, allow_nan=False)
    assert "Not the validation scorecard" in f.table(result)
    assert "3.5 / 6.3" in f.table(result)
    assert "Signed fluxes" in f.table(result)
    assert "Density fluctuation" in f.table(result)
    assert "Energy · y · low" in f.table(result)
    assert "Next-frame loss" in f.table(result)
    assert_allclose(result["persistence"]["mse"], 3.5)
    assert_allclose(result["persistence"]["next_frame_loss"], 3.5)
    assert_allclose(result["persistence"]["std"], 2.0)
    for loc in ("edge", "separatrix", "SOL"):
        q = result["summary"][loc]
        assert_allclose(q["Te"]["median_p90"], [3.5, 6.3])
        for k in ("Te_pdf", "Ti", "ne", "ni", "Qe", "Qi", "E_y", "E_t", "ne_extreme"):
            assert_allclose(q[k]["median_p90"], 0, atol=1e-12)
        raw = result["runs"][PILOT[0]][loc]
        assert raw["A"]["Qe"] > 0 and raw["A"]["Qi"] < 0
        assert abs(raw["quality_A"]["Qe"]["thermal_residual"]) < 1e-11
    with pytest.raises(ValueError, match="Duplicate"):
        f.floor(paths[:-1] + [paths[0]])
    np.savez(paths[0], id="00008", manifest=PIN, report_hash="f" * 64, **toy(0))
    with pytest.raises(ValueError, match="admitted"):
        f.floor(paths)
