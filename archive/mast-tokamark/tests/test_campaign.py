import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from tokop.cli import budget, campaign
from tokop.data.full import partition, validate_ids
from tokop.data.manufactured import STATS, fixture
from tokop.data.source import DATA, UPSTREAM
from tokop.data.windows import PROFILES, features, normalization
from tokop.metrics.campaign import aggregate, pulse_comparisons
from tokop.metrics.scores import baseline, score
from tokop.models.operator import Operator
from tokop.run import load_model

CONFIG = Path("configs/h100.yaml")


def test_frozen_campaign_models_and_legacy_defaults():
    cfg = campaign.settings(CONFIG)
    expected = [103058, 106386, 204690, 808210, 1594642, 25441810]
    assert cfg["seeds"] == list(range(17, 25))
    assert cfg["replication"] == {"target_train_hours": 6, "last_seed": 40}
    for name, count in zip(cfg["models"], expected, strict=True):
        kind, trial = campaign.trial_config(cfg, name)
        model = Operator(kind, **trial["architecture"])
        assert sum(p.numel() for p in model.parameters()) == count
    legacy = Operator("fno")
    new = Operator("fno", width=32, depth=4, modes=12)
    new.load_state_dict(legacy.state_dict())
    x = features(fixture(1), STATS, "benchmark_replay")
    torch.testing.assert_close(legacy(*x), new(*x), atol=0, rtol=0)


@pytest.mark.parametrize("bad", [{"width": 0}, {"depth": 0}, {"modes": 70}, {"modes": -1}])
def test_invalid_architecture(bad):
    with pytest.raises(ValueError):
        Operator("fno", **bad)
    with pytest.raises(ValueError):
        Operator("local", modes=1)


def test_partition_and_manifest_shot_coverage():
    w = fixture(6)
    train, val = w.take(slice(0, 2)), w.take(slice(2, None))
    manifest = {}
    for k, data in [("train", train), ("val", val)]:
        manifest[k] = data.shot_id.tolist()
        manifest[k + "_audit"] = {"eligible_windows": dict.fromkeys(map(str, data.shot_id), 1)}
    validate_ids(train, val, manifest)
    chosen, report = partition(val, [-3, -4])
    np.testing.assert_array_equal(chosen.shot_id, [-3, -4])
    np.testing.assert_array_equal(report.shot_id, [-5, -6])
    with pytest.raises(ValueError):
        partition(val, [-3, 42])
    manifest["val"][0] = -1
    with pytest.raises(ValueError, match="overlap"):
        validate_ids(train, val, manifest)


def test_gpu_cap_is_cumulative_across_restarts(tmp_path, monkeypatch):
    now = 0
    monkeypatch.setattr(budget, "monotonic", lambda: now)
    path = tmp_path / "time.json"
    b = budget.Budget(path)
    b.approve({"a": 100})
    b.select("a")
    now = 120
    b.flush()
    resumed = budget.Budget(path)
    with pytest.raises(RuntimeError, match="Projected overrun"):
        resumed.approve({"a": budget.PER_FIT - 100})
    with pytest.raises(RuntimeError, match="12h"):
        resumed.approve({str(i): budget.PER_FIT for i in range(6)})
    resumed.select("a")
    now = budget.PER_FIT
    with pytest.raises(RuntimeError, match="budget reached"):
        resumed.check()


def test_no_accidental_cpu_sweep(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="No CUDA"):
        campaign.run(Namespace(config=CONFIG, check=False, profile=False))


def test_resume_preserves_training_and_prediction_contract(tmp_path):
    data = fixture(8)
    train, val, test = data.take(slice(0, 4)), data.take(slice(4, 6)), data.take(slice(6, None))
    cfg = campaign.settings(CONFIG)
    kind, trial = campaign.trial_config(cfg, "wide24")
    trial.update(batch_size=2, epochs=2, architecture={"width": 8, "depth": 2, "modes": 5})
    audit = {
        "stats": STATS,
        "train_shots": 4,
        "train_windows": 4,
        "selection_ids": [-5, -6],
        "manifest_sha256": "test-only",
        "evaluator_std": normalization(STATS, PROFILES)[1].tolist(),
    }
    b = budget.Budget(tmp_path / "time.json")
    args = (
        17,
        campaign.tensors(train, STATS, trial, "cpu"),
        val,
        features(val, STATS, trial["protocol"]),
        audit,
        "cpu",
        b,
    )
    path = tmp_path / "resumed"
    campaign.train_fit(path, kind, {**trial, "epochs": 1}, *args)
    timing = {"epoch_estimate_s": 1, "report_estimate_s": 0.5}
    assert campaign.remaining(path, timing, trial) == 1.5
    campaign.train_fit(path, kind, trial, *args)
    campaign.train_fit(tmp_path / "plain", kind, trial, *args)
    a, c = [torch.load(tmp_path / key / "latest.pt", weights_only=True) for key in ("resumed", "plain")]
    torch.testing.assert_close(a["weights"], c["weights"], rtol=0, atol=0)
    assert len(a["curve"]) == 2
    model, ckpt = load_model(path / "best.pt", "cpu")
    assert len(model.step.mix) == 2 and model.step.mix[0].spectral.shape == (5, 8, 8, 2)
    assert ckpt["cohort"]["selection_ids"] == [-5, -6]
    row = campaign.evaluate_fit(path, test, {}, audit, "cpu", b)
    assert row == json.loads((path / "scores.json").read_text())
    assert set(row["report"]["per_shot"]) == {"-7", "-8"}
    assert campaign.remaining(path, timing, trial) == 0
    merged = aggregate([{"persistence": row, "local": row, "wide24": row}], ["local", "wide24"])
    assert merged["report"]["paired"]["wide24 minus local"]["delta"] == 0


def test_end_to_end_dry_campaign_and_completed_fit_reuse(tmp_path, monkeypatch):
    cfg = campaign.settings(CONFIG)
    cfg.update(
        seeds=[17],
        replication={"target_train_hours": 6, "last_seed": 20},
        models={
            "local": {"kind": "local", "width": 4, "depth": 1},
            "fno24": {"kind": "fno", "width": 4, "depth": 1, "modes": 4},
        },
    )
    cfg["training"].update(epochs=1, batch_size=2)
    audit = {
        "stats": STATS,
        "train_windows": 4,
        "train_shots": 4,
        "manifest_sha256": "synthetic",
        "selection_ids": [-5, -6],
        "evaluator_std": normalization(STATS, PROFILES)[1].tolist(),
    }
    w = fixture(8)
    report = w.take(slice(6, None))
    report.channel_coords[:] = np.linspace(0.3, 1.49, 120)
    history = np.tile(np.arange(6.0), (2, 1))
    cases = {"isolated": (report, history)}
    monkeypatch.setattr(campaign, "OUT", tmp_path)
    monkeypatch.setattr(
        campaign, "load_data", lambda: (audit, w.take(slice(0, 4)), w.take(slice(4, 6)), report, cases)
    )
    monkeypatch.setattr(
        campaign, "profile", lambda *args: {"epoch_estimate_s": 1, "report_estimate_s": 1}
    )
    # Each complete pair contributes 3 h of simulated epoch time. Only one extra round fits the goal.
    original = campaign.train_fit

    def timed_fit(path, *args):
        original(path, *args)
        curve = json.loads((path / "curve.json").read_text())
        curve[0]["train_seconds"] = 5400
        campaign.atomic_json(path / "curve.json", curve)

    monkeypatch.setattr(campaign, "train_fit", timed_fit)
    args = Namespace(profile=True)
    b = budget.Budget(tmp_path / "budget.json")
    campaign.execute(args, cfg, b, device="cpu")
    assert not list(tmp_path.glob("*/best.pt"))
    args.profile = False
    campaign.execute(args, cfg, b, device="cpu")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["seeds"] == [17, 18]
    assert summary["train_seconds"] == 6 * 3600
    assert not (tmp_path / "local-19").exists()
    assert summary["report"]["paired"]["fno24 minus local"]["n_shots"] == 2
    assert (
        summary["pulses"]["isolated"]["3sd"]["fno24 minus local"]["arrival_errors_ms"]["status"]
        == "insufficient_cohort"
    )
    monkeypatch.setattr(campaign, "train_fit", lambda *args: pytest.fail("Retrained completed fit"))
    campaign.execute(args, cfg, b, device="cpu")
    (tmp_path / "local-17/pred.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed completed fit"):
        campaign.execute(args, cfg, b, device="cpu")


def test_pulse_pairing_requires_joint_arrivals_across_all_seeds():
    def events(ids, value):
        return {
            "pulses": {
                "sustained": {
                    "3sd": {
                        "arrival_errors_ms": dict.fromkeys(ids, value),
                        "peak_errors_eV": dict.fromkeys(range(12), value),
                    }
                }
            }
        }

    s1 = {"local": events(range(11), 5), "wide24": events(range(10), 0)}
    s2 = {"local": events(range(1, 11), 5), "wide24": events(range(11), 5)}
    row = pulse_comparisons([s1, s2], ["local", "wide24"])["sustained"]["3sd"]["wide24 minus local"]
    assert row["arrival_errors_ms"] == {"n_shots": 9, "status": "insufficient_cohort"}
    assert row["peak_errors_eV"]["delta"] == -2.5


@pytest.mark.skipif(
    not (UPSTREAM.exists() and (DATA / "manifest.json").exists()), reason="Needs pilot audit"
)
def test_portable_evaluator_matches_upstream():
    from tokop.data.tokamark import prepared

    w, stats, _ = prepared("val")
    from tokamark.tasks import get_signals_metadata

    _, scales = normalization(get_signals_metadata(), PROFILES)
    pred = baseline(w, stats, "persistence") * 0.9
    portable = score(w, pred, stats, evaluator_std=scales)
    upstream = score(w, pred, stats, official=True)
    assert portable["per_shot"] == pytest.approx(upstream["per_shot"], abs=1e-8)
    assert portable["nrmse"] == pytest.approx(upstream["nrmse"], abs=1e-8)
