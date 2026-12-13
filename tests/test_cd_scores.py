from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import cd_scores

    return cd_scores


def test_predecessors_follow_execution_order(scores):
    ordered = scores.pairs(scores.cp.cd.ORDER)
    assert len(ordered) == len(set(ordered)) == 24
    assert ordered[:4] == [
        ("D2.0", "C2.0"),
        ("C2.0", "C1"),
        ("D2.0", "D1"),
        ("D2.0", "C2.0", "D1", "C1"),
    ]
    assert ("D2.1", "C2.1", "D2.3", "C2.3") in ordered
    with pytest.raises(ValueError):
        scores.pairs([0, 1, 2])


def test_common_contours_by_contrast(scores):
    import cd_reconstruction as recon

    ids = np.array([5, 5, 7, 9])
    values = {k: np.ones((4, 5, 4)) for k in ("C1", "D1", "C2.0", "D2.0")}
    values["C1"][0, 0, 3] = np.nan
    values["D2.0"][1, 2, 3] = np.nan
    values["D2.0"][0, :, 3] = 100
    out = recon.fields(ids, values, scores.pairs([0]))
    assert out["estimates"]["C1"]["closed_fraction"] == 0.95
    both = out["common_boundary_cm"]["D2.0-C2.0"]
    assert both["D2.0"]["origins"] == both["C2.0"]["origins"] == 3
    assert out["common_boundary_cm"]["D2.0-C2.0-D1-C1"]["C1"]["shots"] == 2
    values["D1"][0, 3, 1] = np.nan
    with pytest.raises(ValueError):
        recon.fields(ids, values, scores.pairs([0]))


def test_interaction_on_shared_support(scores):
    labels = scores.pairs([0])[-1]
    maps = {
        k: [{str(i): float(i + j + baseline) for i in range(12)} for j in range(5)]
        for k, baseline in zip(labels, (2, 4, 7, 8), strict=True)
    }
    out = scores.ref.comparison(labels, maps)
    assert out["delta_by_seed"] == [-1.0] * 5
    del maps["C1"][0]["1"]
    with pytest.raises(ValueError):
        scores.ref.comparison(labels, maps)
    assert scores.ref.comparison(labels, maps, allow_missing=True)["n_shots"] == 11
