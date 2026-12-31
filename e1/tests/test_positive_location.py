"""Verify separate failure supports and fixed-mode partitions."""

import numpy as np
import pytest

from gyrofluid.limiter.progress import flagged_state
from gyrofluid.positive import alignment, location


@pytest.mark.parametrize("ny", [24, 48])
def test_one_rotation_and_incoherent_shape(ny):
    rng = np.random.default_rng(1284)
    a = rng.normal(size=(4, ny, 2))
    b = np.roll(a, 5, axis=1)
    summary, bins = alignment.phase(a, b)
    assert summary["roll"] == 5
    assert summary["best_integer"] == pytest.approx(1)
    assert all(r["coherence"] == pytest.approx(1) for r in bins)
    c = np.zeros_like(a)
    c[0] = a[0]
    d = np.zeros_like(a)
    d[1] = a[0]
    summary, _ = alignment.phase(c, d)
    assert summary["power_bound"] == pytest.approx(1)
    assert summary["independent_phases"] == 0


def test_disjoint_regions_have_signed_projections():
    ref = np.ones((36, 16), complex)
    pred = -ref.copy()
    pred[2:11] = 1j
    pred[11:] = 0
    a, b, c = location.partition(ref * 0.5, ref, pred)
    assert a["gain"] == pytest.approx(2)
    assert a["model_share"] == pytest.approx(2 / 11)
    assert b["model_share"] == pytest.approx(9 / 11)
    assert a["projection"] == pytest.approx(-1)
    assert b["projection"] == pytest.approx(0)
    assert c["projection"] == 0 and c["cosine"] is None
    assert a["persistence"] == pytest.approx(0.5)


def test_no_projection_onto_zero():
    a = np.ones((36, 16), complex)
    for row in location.partition(a * 0, a * 0, a):
        assert row["gain"] is None and row["projection"] is None
        assert row["start_share"] is None and row["ref_share"] is None


def test_unrecoverable_n_with_good_cell_mean():
    raw = np.tile([1.0, 0.0, 1.5, 1.0], (2, 2, 2, 3, 8, 1))
    w = np.ones((2, 2, 8))
    w[:, :, 0] = 2
    raw[0, 1, 1, 2, 0, 0] = -0.5
    stop = {"species": "elc", "x": 1, "y": 2, "z": 1, "node": 0}
    a, b = location.failures(raw, w, stop)
    assert a["nonpositive_n"] == a["n_loss_cells_positive_N"] == 1
    assert a["nonpositive_N"] == a["bad_means"] == 0
    assert a["n_bar"] == pytest.approx(6 / 9)
    assert a["total_possible"] == a["fixed_P_possible"] == 1
    assert not a["n_unchanged_possible"]
    assert b["reported"] == 0 and b["n_bar"] is None and b["bad_gauss"] == 0


def test_inadequate_thermal_energy():
    u = np.tile([1.0, 2.0, 1.5, 1.0], (2, 1, 1, 1, 8, 1))
    s = {"species": "ion", "x": 0, "y": 0, "z": 0, "node": 1}
    a, b = location.failures(u, np.ones((1, 1, 8)), s)
    assert b["thermal_bar"] == -0.5 and not b["total_possible"]
    assert a["no_thermal_reserve"] == b["no_thermal_reserve"] == 1


@pytest.mark.parametrize("ny", [24, 48])
def test_gain_does_not_determine_power_or_phase(ny):
    y = np.arange(ny)
    a = np.zeros((36, ny, 16))
    a[:2] = (np.cos(2 * np.pi * 7 * y / ny) + (-1.0) ** y)[:, None]
    a += np.arange(36)[:, None, None]
    b = 2 * a
    summary, bins = location.sector(a, b, -b)
    assert summary["model_inner_share"] == pytest.approx(1)
    assert summary["model_cosine"] == pytest.approx(-1)
    assert summary["model_overlap"] == pytest.approx(1)
    assert summary["start_amplitude_ratio"] == pytest.approx(0.5)
    assert summary["model_peak"] == ny // 2
    assert bins[-1]["model_share"] == pytest.approx(2 / 3)
    assert bins[6]["model_share"] == pytest.approx(1 / 3)


def test_intervening_corner_preserves_flag():
    row = {"bad_face": "0", "bad_corner": 0, "bad_gram": 0, "gram_hits": 0}
    assert not flagged_state(row)
    assert flagged_state(row | {"prior_stage_flag": "1"})
    assert flagged_state(row | {"gram_hits": "1"})
