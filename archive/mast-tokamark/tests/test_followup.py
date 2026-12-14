"""Tests for the frozen follow-ups; no MAST stores or cloud access needed."""

import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from tokop.data.manufactured import STATS, fixture
from tokop.models.operator import Operator


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_matched_counts_and_past_only():
    import followup_gpu as gpu

    plan, arms = gpu.settings()
    assert plan["seeds"] == list(range(17, 27))
    n = [803742, 803742, 103058, 106386, 808210]
    w = fixture(2)
    w.actuator_x[:, 25, 0] = np.nan
    w.actuator_x[:, 19, 1] = 8
    for (name, (kind, cfg)), count in zip(arms.items(), n, strict=True):
        model = Operator(kind, **cfg["architecture"])
        assert sum(p.numel() for p in model.parameters()) == count
        if name in plan["stages"]["past"]:
            assert gpu.check_past(w, STATS, cfg, model, "cpu") == 2 * 200 * 4
            controls = gpu.inputs(w, STATS, cfg)[2]
            assert controls[0, 19, 1] == 8
            assert not torch.count_nonzero(controls[:, 20:])
        else:
            assert cfg["protocol"] == "benchmark_replay"
            assert gpu.inputs(w, STATS, cfg)[2][0, 20, 2] != 0
            assert [b.stencil.dilation[0] for b in model.step.mix] == (
                [1, 2, 4, 8] if kind == "dilated" else [1] * 4
            )
    for k in ("local", "dilated"):
        with torch.device("meta"):
            assert sum(p.numel() for p in Operator(k, width=512).parameters()) == 25203218


def test_paired_interaction_uses_same_shots_and_weights_each_seed():
    from followup_scores import comparison

    # (A-B)-(C-D) = (4-2)-(5-1)=-2. A seed with an extra outlier must not affect any term.
    names = ("a", "b", "c", "d")
    data = {
        name: [dict.fromkeys(map(str, range(10)), x) for x in (value - 1, value + 1)]
        for name, value in zip(names, [4, 2, 5, 1], strict=True)
    }
    data["a"][0]["extra"] = 1e6
    with pytest.raises(ValueError, match="support"):
        comparison(names, data)
    result = comparison(names, data, allow_missing=True)
    assert result["delta"] == -2 and result["n_shots"] == 10
    assert result["delta_by_seed"] == [-2, -2] and result["ci95"] == [-2, -2]
    del data["d"][1]["0"]
    result = comparison(names, data, allow_missing=True)
    assert result["n_shots"] == 9 and "delta" not in result


def test_map_support_and_absolute_error_before_seed_average():
    from response_report import native

    h = np.ones((11, 6, 2))
    h[0, 2, :] = np.nan
    target = np.full((11, 10, 2), 2.0)
    target[1, 0, 1] = np.nan
    pred = {"local": np.stack([target - 2, target + 2]), "candidate": np.stack([target + 1, target - 1])}
    maps = native(target, h, pred)
    assert maps["support"][0].tolist() == [10, 9]
    assert np.isnan(maps["candidate_diff"][0, 1])
    assert maps["truth"][0, 0] == 1
    assert maps["candidate_diff"][0, 0] == -1
    assert maps["candidate_bias"][0, 0] == 0


def test_miss_never_counted_as_a_zero_timing_error():
    from response_report import metrics

    h = np.tile(np.arange(6.0), (12, 1))
    truth = np.full((12, 10), 20.0)
    truth[-1, :] = 0.0
    local = np.stack([truth, truth])
    pred = local.copy()
    pred[0, 0, :] = 0.0
    pred[1, -1, :] = 20.0
    pred[:, 1:11, 0] = 0.0
    row = metrics(truth, {"local": local, "model": pred}, h, np.arange(12), 3)
    assert row["observed_arrivals"] == 11
    assert row["detection"]["model"]["misses_per_seed"] == 0.5
    assert row["detection"]["model"]["false_per_seed"] == 0.5
    assert row["contrasts"]["model-local"]["arrival"]["n_shots"] == 10
    assert row["contrasts"]["model-local"]["arrival"]["delta"] == 5.0


def test_conservative_known_closure_and_wrong_context():
    import closure_check as cl

    for law, model in [("local", "local"), ("distant", "global")]:
        result = cl.compare(17, law, model)
        assert result["max_relative_drift"] < 1e-10
        assert max(result["relative_flow_l2"]) < 1e-5
        assert result["limited_faces"] == 0
    assert min(cl.compare(17, "distant", "local")["relative_flow_l2"]) > 0.01


def test_probe_decision_has_no_training_side_effects():
    import probe_capacity as gate

    assert gate.decision({"a": {"oom": True}}) == "full_batch_oom"
    assert gate.decision({"a": {"projected_seconds": 7201}}) == "over_2h_per_fit"
    assert gate.decision({"a": {"projected_seconds": 4500}}) == "over_12h_matched_stage"
    assert gate.decision({"a": {"projected_seconds": 100}}) == "review_before_training"


def test_cloud_payload_separates_campaign_paths_and_omits_raw_data():
    import scw_followup as ctrl

    def files():
        with tarfile.open(fileobj=io.BytesIO(ctrl.bundle())) as tar:
            return set(tar.getnames())

    archive = files()
    assert "scripts/followup.sh" in archive and "scripts/probe_capacity.py" not in archive
    assert not any(n.endswith((".npz", ".pt", ".npy")) or ".cache" in n for n in archive)
    assert ctrl.RUNS != ctrl.cloud.RUNS and ctrl.WORK != ctrl.cloud.WORK
