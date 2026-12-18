from dataclasses import replace

import numpy as np
import pytest

from forecast.data import Run
from forecast.exports import cohort
from forecast.metrics import aggregate, evaluate, score_run
from forecast.stats import Windows, fit, population


def example(case, steps=12):
    t = np.arange(steps)
    x = np.broadcast_to(t[:, None, None, None, None], (steps, 9, 2, 2, 2)).astype(np.float32).copy()
    x[:, :, :, 1, :] += 0.5
    geo = np.ones((11, 2, 2, 2), dtype=np.float32)
    return Run(case, t, 2e-6 * t, t >= 8, x, geo, case.sid)


def test_pooled_not_averaged_variances():
    a = np.array([[1.0, 2.0, 3.0], [20.0, 30.0, 41.0]]) + 1e7
    b = np.array([[5.0], [-5.0]]) + 1e7
    stats = population([a, b])
    both = np.hstack([a, b])
    np.testing.assert_allclose(stats.mean, both.mean(1))
    np.testing.assert_allclose(stats.std, both.std(1))
    with pytest.raises(ValueError, match="Constant"):
        population([np.ones((2, 6))])


def test_run_balance_and_true_histories():
    runs = [example(c, steps=9 + i) for i, c in enumerate(cohort("pilot"))]
    scales = fit(runs, "pilot")
    assert scales.controls.constant.tolist() == [True, False, False]
    values = np.concatenate([r.fields for r in runs]).astype("f8")
    np.testing.assert_allclose(scales.fields.std, values.std(axis=(0, 2, 3, 4)))
    score, rows = evaluate(runs, "pilot", scales)
    assert score["targets"] == sum(range(1, 9))

    def mean_only(history, geometry, controls):
        last = history[:, -1]
        return np.broadcast_to(last.mean(3, keepdims=True), last.shape)

    direct, _ = evaluate(runs, "pilot", scales, mean_only)
    assert direct["mse"] == pytest.approx(score["last_binormal_mean_only"]["mse"], rel=1e-6)
    np.testing.assert_allclose(score["mse"], 1 / scales.fields.std[0] ** 2)
    assert all(r.switches == 1 for r in rows)
    first, second = rows[0], rows[-1]
    result = aggregate([replace(first, mse=np.zeros(9)), replace(second, mse=np.full(9, 4.0))])
    assert result["mse"] == 2
    assert min(first.correlation) > 0.99999
    np.testing.assert_allclose(first.mean_mse, first.mse)
    np.testing.assert_allclose(first.fluctuation_mse, 0, atol=1e-14)
    np.testing.assert_allclose(first.switch_contribution, first.mse)
    seen = []

    def predict(history, geo, controls):
        assert history.shape[1:] == (8, 9, 2, 2, 2)
        assert geo.shape == (11, 2, 2, 2) and controls.shape == (3,)
        seen.extend(history[:, -1, 0, 0, 0, 0])
        return history[:, -1] + (1 / scales.fields.std + 2)[:, None, None, None]

    s = score_run(runs[-1], scales, predict, batch=3)
    np.testing.assert_allclose(s.mse, 4, rtol=1e-6)
    expected = scales.fields.apply(runs[-1].fields, 1)
    np.testing.assert_allclose(seen, expected[7:-1, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="Invalid prediction"):
        score_run(runs[0], scales, lambda x, *args: x[:, -1] * np.nan)


def test_sampler_and_fit_gates():
    pilot = [example(c) for c in cohort("pilot")]
    scales = fit(pilot, "pilot")
    win = Windows(pilot, "pilot", scales, 4)
    h, geo, ctrl, target = win.sample(np.random.default_rng(42), 10)
    assert h.shape == (10, 8, 9, 2, 2, 2) and target.shape == (10, 4, 9, 2, 2, 2)
    assert geo.shape == (10, 11, 2, 2, 2) and ctrl.shape == (10, 3)
    np.testing.assert_allclose(
        np.diff(np.concatenate([h, target], axis=1), axis=1), 1 / scales.fields.std[0], rtol=1e-6
    )
    valid = [example(c) for c in cohort("validation")]
    with pytest.raises(ValueError, match="fit transforms"):
        fit(valid, "validation")
    with pytest.raises(ValueError, match="train32 scales"):
        evaluate(valid, "validation", scales)
    with pytest.raises(ValueError, match="complete frozen"):
        fit(pilot[:-1] + [valid[0]], "pilot")
    with pytest.raises(ValueError, match="changed exports"):
        evaluate(pilot[:-1] + [replace(pilot[-1], marker_sha256="changed")], "pilot", scales)
    scales = fit([example(c) for c in cohort("train32")], "train32")
    valid_windows = Windows(valid, "validation", scales)
    with pytest.raises(ValueError, match="validation"):
        valid_windows.sample(np.random.default_rng(), 8)
    report, _ = evaluate(valid, "validation", scales)
    assert len(report["groups"]) == 2 and all(r["runs"] == 8 for r in report["groups"].values())
