"""Retrospective physical validity, with independent cold and warm clocks."""

from importlib import import_module

import numpy as np
import pytest

stability = import_module("results.E5.m-overlap.stability")


def test_parity_removes_linear_trends_and_ignores_outer_six():
    x = np.arange(36)
    counts = np.stack([x, 2 * x])
    counts[:, 30:] = 900
    a, b, wins = stability.parity(counts)
    assert a == b and not wins
    counts[0, 13:28:2] += 10
    a, b, wins = stability.parity(counts)
    assert a - b == 80 and wins == 1


def test_cold_frame_alignment_and_missing_samples():
    truth = np.zeros((501, 3, 9))
    truth[:, 1, 1] = np.arange(501)
    pred = truth[1:].copy()
    pred[99:149, 1, 1] += 3
    pred[149, 1, 1] = np.nan
    pred[498, 1, 1] -= 50
    pred[499, 1, 1] += 1000
    z = {"truth_trace": truth, "cold_trace": pred, "channels": stability.startup_metrics.TRACE}
    values = stability.cold_bias(z, {}, "example")
    np.testing.assert_equal(values, [3, np.nan, 0, 0, 0, 0, 0, -1])


def test_group_counts_and_error_mass_use_different_denominators():
    group = np.arange(16) % 4 == 0
    counts = np.zeros((16, 100, 6, 36), dtype=int)
    counts[:, :, 2, :] = 1
    counts[group, 50:, 0, 35] = 2
    errors = np.ones((16, 9, 36))
    errors[:, :, -6:] = 5
    biases = np.zeros((16, 8))
    biases[~group] = np.nan
    row, series = stability.analyze("m222", counts, errors, biases, group)
    assert row["first_mse_outer6_share"] == 0.5
    assert row["first_Tpar_e_outer6"] == 16 * 6
    assert row["first_Tpar_e_total"] == 16 * 36
    assert row["warm_ne_group"] == row["warm_ne_total"] == 400
    assert row["warm_ne_group_last50_per_frame"] == 2
    assert [r["mean"] for r in series if r["metric"] == "group_warm_ne_per_frame"] == [0] * 5 + [
        2
    ] * 5
    biases[0, 0] = np.nan
    with pytest.raises(ValueError, match="Incomplete four-power"):
        stability.analyze("m222", counts, errors, biases, group)
