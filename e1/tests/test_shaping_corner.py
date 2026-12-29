import numpy as np
from results.E5.shaping import corner


def test_onset_clock_uses_first_prediction_and_consecutive_frames():
    n = np.zeros((4, 150), dtype=int)
    n[0, :30] = 1000  # Startup, before the search interval.
    n[0, 100:120] = 692
    n[1, 100:] = 691  # 691 / 13,824 is less than 5%.
    n[2, 100:119] = n[2, 120:139] = 900
    n[3, -20:] = 1000
    np.testing.assert_equal(corner.first(n), [202, np.nan, np.nan, 262])


def test_lag_uses_later_of_the_two_component_crossings():
    counts = np.zeros((1, 200, 6), int)
    counts[0, [130, 120, 115], [0, 2, 4]] = 1400
    row = list(corner.lag_table(counts, [True]))[1]
    assert row["fraction"] == 0.05
    assert row["both_electron_components_earlier"] == 1
    assert row["median_lead_us"] == 20


def test_power_order_preserves_same_shapes_and_isolated_positive_case():
    values = np.ones((1020, 15, 34))
    values[:, 0] *= 40e18
    values[[3, 1003], 0, 0] = 4e18
    group, others, low = corner.populations(values)
    assert np.flatnonzero(group).tolist() == [3]
    assert np.flatnonzero(low).tolist() == [3, 1003]
    assert others.sum() == 253
    counts = np.zeros((1020, 150, 6), int)
    counts[[2, 3, 1003], 120:, 0] = 1000
    per_power = list(corner.summarize(counts, values, group))
    assert [r["same_shapes_events"] for r in per_power] == [0, 0, 1, 1]
    assert [r["sustained_events"] for r in per_power] == [0, 0, 1, 2]
