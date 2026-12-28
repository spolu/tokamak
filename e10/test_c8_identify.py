"""E10-C8-I: temporal nuisance cancellation, signed modes and matching."""

import numpy as np

from e10 import c8_drift_fit as fit
from e10 import c8_identify as i
from e10 import c8_identify_report as report


def example():
    rng = np.random.default_rng(42)
    profiles = rng.standard_normal((19, 3, 18, 8))
    profiles[:, 0] *= 0.12
    n = profiles[:, 1] + profiles[:, 2]
    return {"profiles": profiles, "split": np.stack((n, -profiles[:, 2]), 1)}


def test_permanent_offsets_cancel():
    rng = np.random.default_rng(43)
    d = example()
    params = {"N": 0.5, "H": 0.5, "ion": -0.7}
    corr = rng.standard_normal((1, 3, 18, 8, 2, 5))
    mag = abs(rng.standard_normal((19, 3, 18, 8, 2, 5)))
    forecast = i.predictors(d, params)[:, 2]
    d["cross"] = mag * np.exp(1j * (corr - forecast[:, None, :, :, None, None] * fit.WAVE))
    out = i.evaluate(d, params, slice(6))
    np.testing.assert_allclose(out["loss"][1:, :, 2], 0, atol=1e-10)
    np.testing.assert_allclose(out["loss"][:, :, 2], out["loss"][:, :, -1], atol=1e-10)
    assert np.all(out["loss"][0, :, 2] > 0) and np.all(out["loss"][1:, :, 3] > 0)
    assert out["support"][1] == 171 * 48
    assert out["support"][5] == (171 * 48 + 4) // 5
    assert tuple(out["support"][-2:]) == (36 * 48, 45 * 48)
    shifted = d["cross"] * np.exp(-1j * corr)
    np.testing.assert_allclose(
        i.contrast(d["cross"], [0], [4]), i.contrast(shifted, [0], [4]), atol=1e-13
    )


def test_weight_zeros_and_sign():
    z = np.array([[1j, 0, 1], [4, 2, 9j]])
    np.testing.assert_allclose(i.contrast(z, [0], [1]), [[-2j, 0, 3j]])


def test_background_uses_only_strictly_earlier_observations():
    v = example()["profiles"]
    answers = report.history(v, -0.5)
    np.testing.assert_allclose(answers[0, 3], v[1, 0] + v[0, 1] / 2)
    np.testing.assert_allclose(
        answers[4, 4], v[5, 0] + (v[:5, 1].mean(0) - v[5, 2] + v[:5, 2].mean(0)) / 2
    )
    v[6:] += 1e5
    np.testing.assert_array_equal(report.history(v, -0.5)[:5], answers[:5])


def test_conditions_use_same_site_and_inputs_only():
    diff = np.zeros((1, len(i.RULES), 2, 8))
    diff[:, 0, 1] = 0.06
    diff[:, 2, 0, 2:4] = 0.2
    diff[:, 4, 0, 3] = 0.2
    mask = i.selections(diff, np.array([1]), np.array([6]))
    assert np.array_equal(mask.sum((1, 2, 3)), [16, 8, 2, 1, 4, 16, 0])
    assert mask[3, 0, 0, 2]
