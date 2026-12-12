import numpy as np
import pytest

from tokop.cli.rescore import MODELS, added_windows, comparison
from tokop.cli.scale import average_seeds
from tokop.data.manufactured import fixture
from tokop.data.windows import Windows
from tokop.metrics.slices import groups, shot_rmse


def test_extension_excludes_selection_shots_and_keeps_repeated_windows():
    sample = fixture(4)
    original = sample.take([0, 0, 1])
    original.window_index[1] = 1
    expanded = Windows.concat([original, sample.take([2, 3])])
    np.testing.assert_array_equal(added_windows(original, expanded), [False, False, False, True, True])
    with pytest.raises(ValueError, match="No new"):
        added_windows(original, original)
    expanded.window_index[1] += 1
    with pytest.raises(AssertionError, match="window_index"):
        added_windows(original, expanded)


def test_expansion_requires_matched_shots():
    scores = {model: {"1": 0.6, "2": 0.4} for model in (*MODELS, "persistence")}
    scores["attention"] = {"2": 0.3, "1": 0.5}
    result = comparison(scores)
    assert result["nrmse"]["attention"] == pytest.approx(0.4)
    contrast = result["paired"]["attention minus local"]
    assert contrast["ci95"] == pytest.approx([-0.1, -0.1])
    scores["local"].pop("2")
    with pytest.raises(ValueError, match="identical"):
        comparison(scores)


def test_seeds_are_not_independent_shots():
    a = {"fno": {"1": 0.1, "2": 0.5}, "local": {"1": 0.4, "2": 0.4}}
    b = {"local": {"2": 0.4, "1": 0.4}, "fno": {"2": 0.2, "1": 0.6}}
    scores = average_seeds([a, b])
    assert scores["nrmse_by_seed"]["fno"] == pytest.approx([0.3, 0.4])
    delta = scores["paired"]["fno minus local"]
    assert delta["n_shots"] == 2
    assert delta["ci95"] == pytest.approx([-0.05, -0.05])
    del b["fno"]["2"]
    with pytest.raises(ValueError, match="Mixed shots"):
        average_seeds([a, b])


def test_exploratory_slices_exclude_missing_readings_and_partial_traces():
    errors = np.array([[[1.0, np.nan]], [[9.0, 9.0]], [[np.nan, np.nan]]])
    result = shot_rmse(errors, np.isfinite(errors), np.array([1, 1, 2]))
    assert result == {"1": pytest.approx((19 / 3) ** 0.5)}
    w = fixture(3)
    w.actuator_x[:, 20:, 2] = 0
    w.actuator_x[1, 20:, 2] = 1e5
    w.actuator_x[2, 20, 2] = np.nan
    masks = dict(groups(w))
    np.testing.assert_array_equal(masks["nbi_below_100kW"].ravel(), [True, False, False])
    np.testing.assert_array_equal(masks["nbi_at_least_100kW"].ravel(), [False, True, False])
