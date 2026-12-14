"""Frozen split and normalization contracts on manufactured inputs."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def regimes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import regime_data

    return regime_data


def test_each_split_keeps_ties_and_excludes_unknowns(regimes):
    ids = np.arange(1001)
    desc = np.r_[np.arange(850.0), np.full(150, 900.0), np.nan]
    sets, cut = regimes.partition("beam", desc, ids)
    assert cut == 900
    np.testing.assert_array_equal(sets["shift"], np.arange(850, 1000))
    assert sets["excluded"].tolist() == [1000]
    assert sets["selection"].tolist() == list(range(100))
    assert sets["control"].tolist() == list(range(100, 350))
    assert sets["fit"].tolist() == list(range(350, 850))
    campaign = np.array(["M5"] * 400 + ["M6"] * 400 + ["M7"] * 200 + ["Unknown"])
    sets, cut = regimes.partition("campaign", campaign, ids)
    assert cut == "M7" and set(campaign[sets["fit"]]) == {"M5", "M6"}
    assert sets["excluded"].tolist() == [1000] and len(sets["shift"]) == 200


def test_no_heldout_or_postcut_values_in_normalizer(regimes):
    rng = np.random.default_rng(42)
    x = {
        "profile_x": rng.normal(size=(20, 120, 2)),
        "actuator_x": rng.normal(size=(20, 220, 4)),
        "actuator_t": np.broadcast_to(np.arange(220)[None, :, None], (20, 220, 4)),
        "t0": np.full(20, 20),
        "shot_id": np.repeat([1, 2], 10),
    }
    before = regimes.moments(x, [1])
    assert before[regimes.CONTROLS[0]]["count"] == 200
    x["profile_x"][10:] = np.nan
    x["actuator_x"][10:] = 1e20
    x["actuator_x"][:, 20:] = np.nan
    assert regimes.moments(x, [1]) == before
    x["actuator_x"][0, 19] = 1e9
    assert regimes.moments(x, [1]) != before


def test_require_density_coverage_and_complete_ramps(regimes):
    x = {
        "profile_x": np.full((20, 120, 2), np.nan),
        "actuator_x": np.full((20, 220, 4), 2e5),
        "actuator_t": np.broadcast_to((0.1 + np.arange(220) * 0.00025)[None, :, None], (20, 220, 4)),
    }
    x["profile_x"][:3, :12, 1] = np.array([2, 4, 10])[:, None]
    x["profile_x"][10:, :11, 1] = 5
    x["actuator_x"][:, 200, 0] = 4e5
    x["actuator_x"][11:, 10, 0] = np.nan
    density, current = regimes.descriptors(x)
    np.testing.assert_array_equal(density, [4, np.nan])
    np.testing.assert_array_equal(current, [2e5, np.nan])
