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


def test_review_only_waits_for_retained_fits(scores):
    import cd_review as review

    assert review.required("preview") == {"C2.0-17", "C2.0-18", "D2.0-17", "D2.0-18"}
    for i, step in enumerate(scores.cp.cd.ORDER, 1):
        keys = review.required(step)
        assert len(keys) == 6 * i and keys <= scores.screen.GRID
    assert review.required(5) == scores.screen.GRID


def test_three_seed_or_paired_preview_only(scores):
    assert scores.screen.SEEDS == (17, 18, 19)
    for stages, seeds in [((0,), (17, 19)), ((0, 2), (17, 18)), ((0,), tuple(range(17, 22)))]:
        with pytest.raises(ValueError, match="previewed"):
            scores.summary({}, "", {}, stages, seeds=seeds)


def test_common_contours_by_contrast(scores):
    import cd_reconstruction as recon

    ids = np.array([5, 5, 7, 9])
    values = {k: np.ones((4, 3, 4)) for k in ("C1", "D1", "C2.0", "D2.0")}
    values["C1"][0, 0, 3] = np.nan
    values["D2.0"][1, 2, 3] = np.nan
    values["D2.0"][0, :, 3] = 100
    out = recon.fields(ids, values, scores.pairs([0]))
    assert out["estimates"]["C1"]["closed_fraction"] == pytest.approx(11 / 12)
    both = out["common_boundary_cm"]["D2.0-C2.0"]
    assert both["D2.0"]["origins"] == both["C2.0"]["origins"] == 3
    assert out["common_boundary_cm"]["D2.0-C2.0-D1-C1"]["C1"]["shots"] == 2
    values["D1"][0, 2, 1] = np.nan
    with pytest.raises(ValueError):
        recon.fields(ids, values, scores.pairs([0]))


def test_coverage_counts_origins_not_tokens(scores):
    import cd_coverage
    import torch

    calibrated = torch.tensor([[True, True], [False, False], [True, True]])
    masks = {
        "confined": torch.tensor([[True, True], [True, False], [False, False]]),
        "physical": calibrated.clone(),
        "shell": torch.tensor([[True, True], [False, False], [False, False]]),
    }
    assert cd_coverage.counts(masks, calibrated) == {
        "confined": {"windows": 2, "sites": 3},
        "physical": {"windows": 2, "sites": 4},
        "shell": {"windows": 1, "sites": 2},
    }
    for i in [1, 2]:
        bad = masks["shell"].clone()
        bad[i, 0] = True
        with pytest.raises(ValueError, match="Unsupported"):
            cd_coverage.counts({**masks, "shell": bad}, calibrated)
    with pytest.raises(ValueError, match="Invalid"):
        cd_coverage.counts({**masks, "confined": masks["confined"].float()}, calibrated)


def test_unit_split_checks_reference_and_membership(scores, monkeypatch):
    from types import SimpleNamespace

    import cd_coverage

    def mock_score(ids, values, stats, evaluator_std):
        per_shot = {i: float(values[ids == i].mean()) for i in np.unique(ids)}
        return {"per_shot": per_shot, "nrmse": np.mean(list(per_shot.values()))}

    monkeypatch.setattr(cd_coverage, "score", mock_score)
    ids = np.array([5, 5, 6, 7])
    inputs = (SimpleNamespace(shot_id=ids, take=lambda subset: ids[subset]), np.array([3, 5, 2, 0]))
    si = ids == 5
    audit = {"stats": None, "evaluator_std": None}
    result = cd_coverage.unit_scores(*inputs, si, audit, 2.0)
    assert result["unit_supported"] == {"shots": 1, "windows": 2, "nrmse": 4.0}
    assert result["unit_unspecified"] == {"shots": 2, "windows": 2, "nrmse": 1.0}
    with pytest.raises(ValueError, match="reproduce"):
        cd_coverage.unit_scores(*inputs, si, audit, 2.5)
    si[0] = False
    with pytest.raises(ValueError, match="Mixed"):
        cd_coverage.unit_scores(*inputs, si, audit, 2.0)


def test_interaction_on_shared_support(scores):
    labels = scores.pairs([0])[-1]
    maps = {
        k: [{str(i): float(i + j + baseline) for i in range(12)} for j in range(3)]
        for k, baseline in zip(labels, (2, 4, 7, 8), strict=True)
    }
    out = scores.ref.comparison(labels, maps)
    assert out["delta_by_seed"] == [-1.0] * 3
    del maps["C1"][0]["1"]
    with pytest.raises(ValueError):
        scores.ref.comparison(labels, maps)
    assert scores.ref.comparison(labels, maps, allow_missing=True)["n_shots"] == 11
