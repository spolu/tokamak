"""Exercise the guarded screen lifecycle without credentials, network or GPU."""

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from tokop.cli.budget import Budget
from tokop.data.manufactured import STATS, fixture
from tokop.data.source import digest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import screen_gpu

    return screen_gpu


@pytest.mark.parametrize(("stage", "key"), [("actuator", "beamlocal"), ("memory", "h6fno12")])
def test_fit_resume_evaluate_and_mirror(tmp_path, runner, stage, key):
    import screen_scores as offline

    w = fixture(4)
    w.channel_coords[:] = np.linspace(0.3, 1.49, 120)
    cfg = {**runner.info.arms(stage)[1][key], "epochs": 2, "batch_size": 2}
    h = np.repeat(w.profile_x[:, None], 10, axis=1) if stage == "memory" else None
    b = runner.batches(w, STATS, cfg, h, "cpu")
    batch = runner.info.prepare_inputs(w, STATS, cfg, h)
    audit = {"stats": STATS, "manifest_sha256": "fixture", "evaluator_std": [300.0, 1e19]}
    budget = Budget(tmp_path / "budget.json")
    path = tmp_path / key
    args = (path, cfg, 17, b, w, batch, audit, budget, "cpu")
    epoch = runner.fit(*args)
    assert 1 <= epoch <= 2
    before = digest(path / "latest.pt")
    (path / "curve.json").unlink()
    assert runner.fit(*args) == epoch
    assert digest(path / "latest.pt") == before
    with pytest.raises(ValueError, match="resume"):
        runner.fit(path, cfg, 18, *args[3:])
    windows = dict.fromkeys(("selection", "report", "isolated", "sustained"), w)
    row = runner.evaluate(path, cfg, 17, audit, windows, dict.fromkeys(windows, h), budget, "cpu")
    budget.flush()
    assert runner.verified(path) == row
    pred = np.load(path / "pred.npy")
    assert pred.shape == (12, 10, 120, 2)
    np.testing.assert_array_equal(pred[:4], pred[4:8])
    assert np.isfinite(row["report"]["nrmse"])
    cases = {key: (w, np.broadcast_to(np.arange(6.0), (4, 6))) for key in ("isolated", "sustained")}
    data = audit, w, w, cases
    checked = offline.screen_fit(path, cfg, 17, data, dict.fromkeys(windows, h))
    assert checked["report"] == row["report"]
    assert checked["sustained"] == row["report"]
    assert ("complete" in checked) == (stage == "memory")
    assert len(checked["pulses"]["sustained"]["3sd"]["peak_errors_eV"]) == 4
    (path / "pred.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="pred.npy"):
        runner.verified(path)


def test_screen_contrasts(runner):
    import screen_scores as offline

    for stage, total in (("actuator", 30), ("memory", 27)):
        plan, configs = runner.info.arms(stage)
        labels = set(configs)
        if stage == "actuator":
            labels.update(p + m for p in ("past", "replay") for m in ("local", "fno12", "wide24"))
        pairs = offline.contrasts(stage, plan)
        assert len(set(pairs)) == len(pairs) == total
        assert set().union(*pairs) == labels
        if stage == "memory":
            assert ("h10fno12", "h10local", "h1fno12", "h1local") in pairs
        else:
            assert ("replaywide24", "replaylocal", "nobeamwide24", "nobeamlocal") in pairs


def test_checkpoint_io_and_budget_provenance(tmp_path, runner, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    spec = runner.guard("actuator", tmp_path)
    with pytest.raises(ValueError, match="accounting"):
        runner.guard("actuator", tmp_path)
    (tmp_path / "budget.json").write_text(json.dumps({"setup": 20}))
    assert runner.guard("actuator", tmp_path) == spec
    with pytest.raises(ValueError, match="Changed screen"):
        runner.guard("memory", tmp_path)
    cfg = spec["configs"]["beamlocal"]
    model, opt = runner.initialize(cfg, 17, "cpu")
    with pytest.raises(RuntimeError, match="uninitialized"):
        runner.checkpoint_io(tmp_path, model, opt)
    b = runner.batches(fixture(2), STATS, cfg, None, "cpu")
    runner.c.step(model, opt, b, torch.arange(2), cfg)
    assert runner.checkpoint_io(tmp_path, model, opt)["bytes"] > 1e6


def test_screen_deployment_guards(runner, tmp_path, monkeypatch):
    import scw_screen as scw

    monkeypatch.setattr(scw, "PRIOR", tmp_path)
    monkeypatch.setattr(runner, "BASE", tmp_path / "next")
    with pytest.raises(ValueError, match="verification"):
        scw.preflight("actuator")
    (tmp_path / "past.ready").touch()
    with pytest.raises(ValueError, match="probe"):
        scw.preflight("actuator")
    old = tmp_path / "peer/campaign"
    old.mkdir(parents=True)
    for name in ("probe.json", "probe-budget.json"):
        (old / name).touch()
    archive, files = scw.preflight("actuator")
    assert not files
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        names = tar.getnames()
        assert "scripts/screen_gpu.py" in names and "scripts/information.py" in names
        assert all(not name.endswith((".npz", ".pt", ".npy")) and ".cache" not in name for name in names)
        assert not any("07-history" in name for name in names)
    root = runner.BASE / "actuator"
    root.mkdir(parents=True)
    (root / "complete").touch()
    with pytest.raises(FileExistsError):
        scw.preflight("actuator")
