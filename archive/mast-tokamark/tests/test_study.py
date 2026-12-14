import numpy as np
import pytest
import torch
import yaml

from tokop.data.manufactured import STATS, fixture
from tokop.data.windows import features
from tokop.metrics.error_maps import diagnostic_groups, mean_cell_rmse
from tokop.metrics.pulses import RULES, arrival, band, beam_events, compare, outcomes
from tokop.metrics.sensitivity import distance_scores, most_observed, temperature_columns
from tokop.metrics.study import mode_checks
from tokop.models.operator import Operator


def test_mode_checks_nest_seeds_in_shots():
    replicates = {}
    for seed, value in ((17, 0.2), (18, 0.4)):
        added = {k: {"1": 0.4, "2": 0.4} for k in ("local", "dilated", "fno1", "fno24")}
        added["fno4"] = {"2": value, "1": value}
        replicates[seed] = {"added": added}
    result = mode_checks(replicates)["fno4 minus dilated"]
    assert result["n_shots"] == 2
    assert result["ci95"] == pytest.approx([-0.1, -0.1])


def test_cell_map_weights_shots_not_windows():
    errors = np.array([[0, np.nan], [8, np.nan], [4, 9.0]])
    count = np.array([[2, 0], [1, 1]])
    means = mean_cell_rmse(errors, [0, 0, 1], count)
    np.testing.assert_allclose(means, [2, 3])


def test_common_support_and_nbi_slices():
    w = fixture(4)
    w.profile_x[0] = np.nan
    w.profile_x[1] = 0
    w.target_y[1, 5, 0, 0] = np.nan
    w.actuator_x[..., 2] = 0
    w.actuator_x[1:, 20:, 2] = 5e5
    w.actuator_x[2, 0, 2] = np.nan
    w.actuator_x[3, 20:, 2] = 2e5
    groups = dict(diagnostic_groups(w))
    np.testing.assert_array_equal(groups["nbi_transition"].ravel(), [False, True, False, False])
    np.testing.assert_array_equal(groups["nbi_steady"].ravel(), [True, False, False, False])
    masks = [groups["origin_" + k] for k in ("complete", "partial", "missing")]
    np.testing.assert_array_equal(sum(masks), 1)
    np.testing.assert_array_equal(groups["common_5ms"][:, 0], groups["common_50ms"][:, -1])
    assert not groups["common_5ms"][1, 0, 0, 0]
    assert not groups["common_50ms"][0].any()


def test_probes_use_observed_origins_and_keep_first_tie():
    w = fixture(4)
    w.shot_id[:] = [1, 1, 1, 2]
    w.window_index[:] = np.arange(4)
    w.profile_x[[0, 3], :, 0] = np.nan
    chosen = most_observed(w)
    np.testing.assert_array_equal(chosen.window_index, [1])


@pytest.mark.parametrize("name", ["local", "attention", "fno"])
def test_jvp_matches_temperature_finite_difference(name):
    model = Operator(name).eval().requires_grad_(False).double()
    tensors = tuple(t.double() for t in features(fixture(2), STATS, "benchmark_replay"))
    x, *rest = tensors
    jac = temperature_columns(model, tensors, [3, 61], batch_size=1)
    np.testing.assert_array_equal(jac[:, 0], 0)  # masked source
    delta = torch.zeros_like(x)
    delta[:, 61, 0] = 1e-4
    fd = (model(x + delta, *rest) - model(x - delta, *rest)) / 2e-4
    np.testing.assert_allclose(jac[:, 1], fd[..., 0], atol=1e-7)
    far = distance_scores(jac, np.array([[False, True]] * 2), np.abs(np.arange(120) - 61) > 40)
    assert far.shape == (2, 10)
    if name == "local":
        assert far.max() < 1e-12
    else:
        assert far.min() > 0


@pytest.fixture
def rules():
    return yaml.safe_load(RULES.read_text())


def test_beam_screen_shapes_and_required_power_coverage(rules):
    power = np.zeros(320)
    power[120:140] = 1e5
    assert list(beam_events(power, rules)) == [("isolated", 120, 20)]
    power[230] = 1e5
    assert list(beam_events(power, rules)) == [("other", 120, 20)]
    power[120:] = 1e5
    assert list(beam_events(power, rules)) == [("sustained", 120, 200)]
    assert not list(beam_events(power[1:], rules))
    assert not list(beam_events(power[:-1], rules))
    power[119] = np.nan
    assert not list(beam_events(power, rules))


def test_band_requires_three_channels_and_arrival_requires_two_frames(rules):
    coords = np.arange(1.12, 1.181, 0.01)
    values = np.array([[100, 1, 2, 3, np.nan, np.nan, 100], [100, 1, 2, np.nan, np.nan, np.nan, 100]])
    np.testing.assert_allclose(band(values, coords, rules), [2, np.nan])
    assert arrival(np.array([4, 3, 4, 4]), 3, 2) == 2
    assert arrival(np.array([4, 3, 4, 3]), 3, 2) is None
    with pytest.raises(ValueError, match="Incomplete"):
        arrival(np.array([4, np.nan, 4, 4]), 3, 2)


def test_timing_gate_does_not_count_missed_or_false_arrivals(rules):
    history = np.tile([0, 1, 0, 1, 0, 1], (4, 1))
    a, b, none = [5, 5, 0], [1, 3, 3], [0, 1, 0]
    truth = outcomes(np.array([a, none, b, none]), history, 3, rules)
    pred = outcomes(np.array([b, a, none, none]), history, 3, rules)
    row = compare(truth, pred, rules["min_shots"])
    assert row["joint_arrivals"] == row["missed"] == row["false_arrivals"] == 1
    assert row["correct_nonarrivals"] == 1
    assert row["arrival_mae_ms"] is None
    assert compare(truth, pred, 1)["arrival_mae_ms"] == 5
