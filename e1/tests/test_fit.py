import csv
import itertools
import json

import numpy as np
import pytest
import torch

from forecast.data import Run
from forecast.exports import cohort, digest
from forecast.fit import EarlyStop, Schedule, artifacts, select, train
from forecast.metrics import score_run
from forecast.model import AxialT
from forecast.panels import Panel
from forecast.stats import fit


def synthetic(panel):
    rng = np.random.default_rng(42)
    runs = []
    for i, case in enumerate(cohort(panel)):
        length = 24 + i % 5
        ids = np.arange(length)
        ids[18:] += 3
        data = rng.normal(size=(length, 9, 2, 2, 2)).astype("f4")
        geo = rng.normal(size=(11, 2, 2, 2)).astype("f4")
        runs.append(Run(case, ids, ids * 2e-6, ids >= 12, data, geo, case.sid))
    return runs


@pytest.fixture
def panels():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    runs = synthetic("train32")
    scales = fit(runs, "train32")
    return (
        Panel(runs, "train32", scales, "cpu", monitor=4),
        Panel(synthetic("validation"), "validation", scales, "cpu", monitor=4),
    )


def test_device_panel_support_and_score(panels):
    training, valid = panels
    with pytest.raises(ValueError):
        valid.sample(np.random.default_rng(), 2)
    assert len(training.probes) == 32 and all(len(set(a)) == 4 for a in training.probes)
    model = AxialT(grid=(2, 2, 2), width=12, heads=3, depth=1)
    result = valid.measure(model, full=True, batch=4, bf16=False)
    assert result["runs"] == 16 and len(result["group"]) == 2 and len(result["sign"]) == 2
    assert len(result["power"]) == 4

    def predict(history, g, c):
        n = len(history)
        with torch.no_grad():
            return model(
                torch.from_numpy(history),
                torch.from_numpy(g).expand(n, -1, -1, -1, -1),
                torch.from_numpy(c).expand(n, -1),
            ).numpy()

    r = valid.runs[3]
    scores = score_run(r, valid.scales, predict, batch=4)
    np.testing.assert_allclose(scores.mse, result["by_run"][r.case.sid]["mse"], rtol=1e-6)
    assert scores.switches == 1
    assert scores.transient_targets == scores.targets
    np.testing.assert_allclose(scores.transient_contribution, scores.mse)
    rng = np.random.default_rng(123)
    x, _, _, y = training.sample(rng, 5)
    assert x.shape == (5, 8, 9, 2, 2, 2) and y.shape == (5, 1, 9, 2, 2, 2)


def test_log_recovery_and_selection(tmp_path, panels):
    schedule = Schedule(
        batch=2, updates=4, warmup=2, log_every=1, recover_every=2, select_at=(2, 4)
    )
    model = AxialT(grid=(2, 2, 2), width=12, heads=3, depth=1)
    out = tmp_path / "job"
    seen = {}

    def publish(path):
        name = str(path.relative_to(out))
        assert name not in seen
        seen[name] = digest(path)

    result = train(
        model, *panels, {}, out, "unit", publish, lambda: None, plan=schedule, bf16=False
    )
    assert set(seen) == set(artifacts(schedule))
    assert seen[result["checkpoint"]] == result["sha256"]
    assert result["examples"] == 8
    with (out / "updates.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["step"]) for r in rows] == [1, 2, 3, 4]
    np.testing.assert_allclose([float(r["lr"]) for r in rows], [1.5e-4, 3e-4, 1.65e-4, 3e-5])
    with (out / "curves.csv").open() as f:
        curve = list(csv.DictReader(f))
    assert [r["scope"] for r in curve] == ["monitor", "monitor", "full", "monitor", "full"]
    assert all(float(r["train_loss"]) > 0 and float(r["valid_loss"]) > 0 for r in curve)
    assert [int(r["examples"]) for r in curve] == [0, 4, 4, 8, 8]
    assert all(float(a["elapsed_s"]) < float(b["elapsed_s"]) for a, b in itertools.pairwise(curve))
    winner = result["selected"]
    assert winner["scope"] == "full"
    assert winner["valid_loss"] == min(
        float(r["valid_loss"]) for r in curve if r["scope"] == "full"
    )
    saved = json.loads((out / f"scores/{winner['step']:05d}.json").read_bytes())
    assert saved["checkpoint_sha256"] == result["sha256"]
    assert (
        select(
            [
                {"scope": "monitor", "valid_loss": 0, "step": 0},
                {"scope": "full", "valid_loss": 1, "step": 4},
                {"scope": "full", "valid_loss": 1, "step": 2},
            ]
        )["step"]
        == 2
    )
    with pytest.raises(FileExistsError):
        train(model, *panels, {}, out, "unit", publish, lambda: None, plan=schedule, bf16=False)


def test_stop_keeps_best_and_last_without_future_files(tmp_path, panels, monkeypatch):
    plan = Schedule(
        batch=2, updates=6, warmup=1, log_every=1, recover_every=1, select_at=(1, 2, 3, 4, 5, 6)
    )
    losses = iter((1.0, 0.8, 0.83, 0.84, 0.85))
    monkeypatch.setattr(
        panels[1], "measure", lambda model, full, bf16: {"mse": next(losses)} if full else 0.1
    )
    out = tmp_path / "stopped"
    files = set()
    result = train(
        AxialT(grid=(2, 2, 2), width=12, heads=3, depth=1),
        *panels,
        {},
        out,
        "test",
        lambda p: files.add(str(p.relative_to(out))),
        lambda: None,
        plan=plan,
        bf16=False,
        early_stop=EarlyStop(3, 0.01),
    )
    assert result["stop_reason"] == "validation_rise"
    assert result["updates"] == 5 and result["examples"] == 10
    assert result["checkpoint"] == "recover/00002.pt"
    assert result["sha256"] == digest(out / result["checkpoint"])
    assert files == set(artifacts(plan, through=5))
    assert (out / "recover/00005.pt").exists()
    identity = json.loads((out / "identity.json").read_bytes())
    assert identity["settings"]["updates"] == 6
    assert identity["settings"]["early_stop"] == {"patience": 3, "relative_rise": 0.01}


def test_failed_persistence_stops_optimization(tmp_path, panels):
    schedule = Schedule(batch=2, updates=2, warmup=1, log_every=1, recover_every=1, select_at=(2,))
    model = AxialT(grid=(2, 2, 2), width=12, heads=3, depth=1)

    def publish(path):
        if path.suffix == ".pt":
            raise OSError("storage unavailable")

    out = tmp_path / "job"
    with pytest.raises(OSError, match="storage unavailable"):
        train(model, *panels, {}, out, "unit", publish, lambda: None, plan=schedule, bf16=False)
    assert (out / "updates/00001.csv").is_file()
    assert not (out / "updates/00002.csv").exists()
