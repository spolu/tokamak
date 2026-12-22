"""E3-3 aggregation: no partial physical scores and no change of support."""

import copy

import numpy as np
import pytest
from results.E3 import fidelity, structure

from freerun import setup
from freerun.fidelity import save, tails


def test_first_crossing_requires_complete_support():
    hit = {"status": "crossed", "lead_us": 14}
    assert fidelity.crossings([hit, hit])["median_us"] == 14
    for status in ("not_reached", "undefined", "truncated"):
        result = fidelity.crossings([hit, {"status": status, "lead_us": None}])
        assert result[status] == 1 and result["crossed"] == 1
        assert result["median_us"] is None and result["p90_us"] is None
    with pytest.raises(ValueError):
        fidelity.crossings([{**hit, "status": "truncated"}])


def test_missing_physics_is_not_a_resolved_subset():
    quality = {"Te": {"drift_flag": True, "under_sampled": False}}
    pair = {
        k: {"delta": {"Te": 1.5}, "quality_A": quality, "quality_B": quality}
        for k in (*fidelity.SITES, "edge_to_separatrix")
    }
    pairs = {"a": pair, "b": pair}
    base = fidelity.aggregates(pairs, list(pairs), {})
    assert base["edge"]["Te"]["median_p90"] == [1.5, 1.5]
    for count in (1, 0):
        pairs[("a", "b")[count]] = None
        obs = fidelity.aggregates(pairs, list(pairs), base)
        assert obs["edge"]["Te"]["median_p90"] is None
        assert obs["SOL"]["Te"]["n"] == count
        result = fidelity.rules.variability(obs, base, base)
        assert result["SOL"]["Te"]["inconclusive"] and result["SOL"]["Te"]["ratio"] is None
    with pytest.raises(ValueError):
        fidelity.aggregates(pairs, ["a"], base)


def test_grid_and_plane_limits_and_first_invalid():
    limits = setup.frozen()
    grid = np.zeros((100, 6, 36), dtype=int)
    plane = np.zeros((100, 6, 3), dtype=int)
    grid[3, 3, 5] = plane[3, 3, 0] = 1  # one parallel ion sample allowed

    def record(flags, pair):
        return {
            "validity": {
                "by_lead_and_x": grid,
                "plane_by_lead_and_radius": plane,
                "fraction": grid.sum(axis=(0, 2)) / 1382400,
                "plane_counts": plane.sum(axis=(0, 2)),
                "first_invalid_lead": 4,
            },
            "failures": flags,
            "pair": pair,
        }

    fidelity.check_validity(record([], {}), limits)
    grid[9:, 2, 0] = 100
    fidelity.check_validity(record(["grid"], {}), limits)
    grid[99, 0, 26] = plane[99, 0, 2] = 1
    rec = record(["grid", "midplane", "undefined_density_ratio"], None)
    fidelity.check_validity(rec, limits)
    with pytest.raises(ValueError):
        fidelity.check_validity({**rec, "pair": {}}, limits)
    bad = copy.deepcopy(rec)
    bad["validity"]["first_invalid_lead"] = 8
    with pytest.raises(ValueError):
        fidelity.check_validity(bad, limits)
    summaries = list(fidelity.support(np.stack([grid] * 16), "test"))
    assert summaries[26]["ne"] == summaries[-1]["ne"] == 16
    assert summaries[36 + 3]["Tpar_i"] == 16
    assert summaries[36 + 3]["index"] == 8


def test_one_sided_bins_exclude_dc_and_count_nyquist_once():
    angle = 2 * np.pi * np.arange(24) / 24
    signal = 20 + 2 * np.cos(4 * angle) + 3 * np.sin(8 * angle) + 4 * np.cos(12 * angle)
    spectrum = structure.bands(np.tile(signal[None, None, :, None], (2, 3, 1, 4)))
    np.testing.assert_allclose(spectrum, [2, 4.5, 16], rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        structure.bands(signal[None, None, :23, None])
    row = {"A": {"E_y_high": [1, 2, 3], "ne_rms": 3}}
    assert fidelity.power(row, "A", "E_y_high") == 6
    assert fidelity.power(row, "A", "ne_rms") == 9


def test_reject_modified_truth_or_existing_score(tmp_path):
    with pytest.raises(ValueError, match="window cache"):
        tails(tmp_path, [])
    p = tmp_path / "scores.json"
    save(p, {"check": 1})
    with pytest.raises(FileExistsError):
        save(p, {"check": 2})
    assert fidelity.read(p) == {"check": 1}
