"""Rolling sums, matched support, and playback of public E10-SEP-T counts."""

import numpy as np
import pytest

from e9.score import write

from . import sep_parity as parity
from . import sep_time as t
from . import sep_time_report as scores
from .surface_check import load_csv


def test_all_starts_and_non_overlapping_sequences():
    v = np.arange(200)[:, None]
    for n in scores.SLOTS:
        np.testing.assert_array_equal(t.running(v, n).ravel(), np.arange(201 - n) + (n - 1) / 2)
    for n in (0, 201):
        with pytest.raises(ValueError):
            t.running(v, n)
    # 7 possible starts for 2-slot windows. Starts 0, 2, 4 form HMH;
    # starts 1, 3, 5 form MHM. Consecutive starts are NOT consecutive windows.
    h = np.array([1, 0, 0, 1, 1, 0, 1], bool)
    assert scores.pairs_of_windows(h, 2) == {"HH": 1, "HM": 2, "MH": 2, "MM": 0, "HMH": 1}


def test_other_half_and_combined_sign():
    y = np.zeros((200, 1, 1, 3, 4))
    y[..., 0] = -1
    y[:100, ..., 1] = -1
    y[100:, ..., 1] = 2
    data = scores.census(y, 8)
    for key, count in [("yy", 0), ("yn", 93), ("ny", 93), ("nn", 0), ("full", 1), ("adjacent", 0)]:
        assert np.all(data[key] == count)
    assert 0 < data["MH_whole"][0, 0, 0] <= data["MH"][0, 0, 0]
    y[:, :, 0, 0, 1] = 0
    assert not scores.classify(y)["hit"][..., 3].any()
    assert not scores.classify(y)["hit"][..., 0].any()
    with pytest.raises(ValueError):
        scores.census(y[:-1], 8)


def test_coherence_is_window_ratio_not_average_of_fractions():
    rng = np.random.default_rng(99)
    u = rng.normal(size=(200, 34, 12, 3)) + 1j * rng.normal(size=(200, 34, 12, 3))
    u[::4] *= 10
    p, _ = t.coherence(u)
    for k in (0, 8, 157, 192):
        terms = parity.diagnostic(parity.fraction(u[k : k + 8]), (1, 11))
        np.testing.assert_allclose(p[k], (terms[0] + terms[2]) / 2, atol=2e-13)
    u.fill(0)
    with pytest.raises(ValueError):
        t.coherence(u)


def test_joint_reversals_require_all_four_signs():
    a = np.ones((1, 2, 193, 2))
    a[:, :, 8:16, :] *= -1
    a[:, 0, 8, 0] = 1
    rows = {(r["side"], r["metric"]): r for r in scores.reversals(["test"], a)}
    assert rows["both", "joint"]["reversals"] == 7
    assert rows["both", "ni"]["reversals"] == 8
    assert rows["pt", "joint"]["negative"] == 8
    assert rows["both", "joint"]["placements"] == 185


def test_rebuild_aggregates_and_anchor_counts(tmp_path):
    for stem, method in [("summary", scores.summarize), ("reversals", scores.preference)]:
        target = tmp_path / (stem + ".csv")
        write(target, list(method(t.OUT)))
        assert target.read_bytes() == (t.OUT / target.name).read_bytes()
    rows = load_csv(t.OUT / "summary.csv")
    anchor = {
        r["metric"]: int(r["hit"])
        for r in rows
        if (r["panel"], r["us"], r["support"]) == ("pooled116", "400", "shell")
    }
    assert anchor == {"D": 102, "lag": 108, "smooth": 109, "joint": 102}
    for r in rows:
        assert int(r["HH"]) + int(r["HM"]) + int(r["MH"]) + int(r["MM"]) == int(r["doubles"])
        assert int(r["HMH"]) <= int(r["triples"])
        assert int(r["pairs_HMH"]) <= int(r["pairs_HM"])
        if r["us"] == "400":
            assert int(r["hit"]) == int(r["full"]) == int(r["always"])
    for row in load_csv(t.OUT / "restart.csv"):
        if row["region"] in ("closed", "open"):
            assert float(row["archive"]) * float(row["A_mean"]) > 0
