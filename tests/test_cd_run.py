"""Exercise admissions, reservations, checkpointing and routing without a GPU or cloud."""

import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tokop.data.manufactured import STATS, fixture


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import cd_run

    return cd_run


def probes(cp, dt=0.8):
    counts = cp.b.read(cp.cd_smoke.CERT)["checks"]
    io = {"write_s": 0.2, "read_s": 0.1, "reloaded": True}
    out = {}
    for node in range(1, 5):
        for name in cp.probe_arms(node):
            out[name] = {
                "node": node,
                "steps": 100,
                "warmups": 5,
                "updates_s": [dt] * 100,
                "checkpoint": io,
                "parameters": counts[name]["parameters"],
                "microbatch": 128,
                "shell_windows": 10,
                "validation_s": 1.0,
                "panel_s": 0.1,
                "peak_allocated_bytes": 4e10,
                "peak_reserved_bytes": 6e10,
                **cp.p.estimates([dt] * 100, 1.0, io, 0.1, 56410),
            }
    return out


def test_admission(runner):
    cp = runner.plan
    rows = probes(cp)
    plan = cp.admit(rows)
    assert 5 <= plan["epochs"] < 30
    assert max(plan["stage_seconds"].values()) <= 43200
    assert plan["attempts"][-2]["max_stage"] > 43200
    assert sum(plan["seconds"].values()) == sum(plan["stage_seconds"].values())
    keys = [key for shard in plan["shards"].values() for key in shard]
    assert set(keys) == cp.GRID and len(keys) == 60
    assert all(len(s) == 15 for s in plan["shards"].values())
    assert cp.admit(probes(cp, 0.2))["epochs"] == 30
    with pytest.raises(RuntimeError):
        cp.admit(probes(cp, 6))
    with pytest.raises(ValueError):
        cp.admit({**rows, "Z": rows["C2.0"]})
    rows["D2.5"]["shell_windows"] = 0
    with pytest.raises(ValueError):
        cp.admit(rows)
    rows["D2.5"]["shell_windows"] = 1
    rows["C2.0"]["p95_s"] = 0.1
    with pytest.raises(ValueError):
        cp.admit(rows)


def test_seal_and_release(monkeypatch, tmp_path, runner):
    import scw_cd as sc

    monkeypatch.setattr(sc, "ROOT", tmp_path)
    monkeypatch.setattr(sc, "BOOK", tmp_path / "leases.json")
    monkeypatch.setattr(sc, "fingerprint", lambda: {"sha": "abc"})
    sc.reserve("123")
    with pytest.raises(RuntimeError):
        sc.reserve("124")
    for i in sc.NODES:
        sc.settle("123", i)
    charged = sc.charge(sc.book())
    assert charged > 0
    sc.reserve("124")
    base = tmp_path / "124"
    rows = probes(sc.cp)
    for i in sc.NODES:
        dest = base / f"probe{i}" / "campaign"
        dest.mkdir(parents=True)
        (base / f"m{i}").mkdir()
        sc.atomic_json(dest / "campaign.json", sc.fingerprint())
        sc.atomic_json(dest / "profile.json", {k: v for k, v in rows.items() if v["node"] == i})
        (base / f"m{i}" / "ready").write_text(sc.digest(dest / "profile.json"))
    sc.seal("124")
    spec = sc.b.read(base / "plan.json")
    assert spec["plan"] == sc.cp.admit(rows, charged)
    for i in sc.NODES:
        assert sc.lease("124", i)["keys"] == spec["plan"]["shards"][str(i)]
        sc.settle("124", i)
    with pytest.raises(RuntimeError):
        sc.reserve("125")


def test_worker_limits(tmp_path, runner):
    q = runner.Quota(tmp_path / "ledger.json", time.time() + 500, {"arm": 5})
    with pytest.raises(ValueError):
        q.select("notassigned")
    with pytest.raises(TimeoutError):
        q.select("arm")


def test_train_restart_and_evaluate(runner, tmp_path, monkeypatch):
    fit = runner.cd_fit
    import cd_data

    p = fit.p
    w = fixture(6)
    w.actuator_t = w.actuator_t.copy()
    stats = {"sensor_mean": np.zeros(115), "sensor_std": np.ones(115), "sensor_use": np.ones(115, bool)}
    inputs = p.b.prepare(
        w, np.repeat(w.profile_x[:, None], 10, axis=1), np.ones((6, 10, 115)), STATS, stats, "cpu"
    )
    inputs = cd_data.Inputs(*inputs, torch.full((6,), 0.015), torch.tensor([True, False] * 3))
    field = torch.randn(2, 65, 65)
    geometry = torch.randn(2, 3)
    contour = torch.zeros(2, 32, 2)
    for x in field, geometry, contour:
        x[0] = torch.nan
    ds = p.b.Dataset(
        inputs, torch.randn(6, 10, 120, 2), torch.arange(60).view(6, 10) % 2, field, geometry, contour
    )
    obj = p.b.Objective(
        torch.randn(256, 4225) / 65, torch.zeros(259), torch.ones(259), torch.ones(3), torch.ones(2)
    )
    names = ("train", "selection", "report", "isolated", "sustained")
    data = dict.fromkeys(names, ds)
    windows = dict.fromkeys(names, w)
    audit = {"stats": STATS, "evaluator_std": [300.0, 1e19]}
    cfg = {"training": {"epochs": 2, "microbatch": 3, "patience": 8}, "name": "C2.5", "seed": 17}
    budget = runner.Quota(tmp_path / "budget.json", time.time() + 300, {"C2.5-17": 200})
    budget.select("C2.5-17")
    args = (cfg, audit, windows, data, obj, budget, "cpu")
    first = tmp_path / "interrupted"
    other = tmp_path / "matched"
    save = fit.atomic_json

    def interrupt(path, value):
        if path.name == "curve.json":
            raise InterruptedError
        save(path, value)

    with monkeypatch.context() as mx:
        mx.setattr(fit, "atomic_json", interrupt)
        with pytest.raises(InterruptedError):
            fit.training(first, *args)
    assert (first / "latest.pt").is_file() and not (first / "curve.json").exists()
    assert fit.training(first, *args) == fit.training(other, *args)

    def values(path):
        return [r["selection_nrmse"] for r in json.loads((path / "curve.json").read_text())]

    np.testing.assert_array_equal(values(first), values(other))
    result = fit.evaluate(first, *args)
    assert result["layout"] == [["report", 6], ["isolated", 6], ["sustained", 6]]
    assert result["prediction_sha256"] == runner.m_fit.verified(first, cfg)["prediction_sha256"]
    assert np.load(first / "pred.npy").shape == (18, 10, 120, 2)
    aux = torch.load(first / "panel.pt", weights_only=True)
    assert aux["routes"]["physical"][:, 0].tolist() == [True, False] * 3
    assert aux["routes"]["defect"].max() < 1e-4
    assert aux["field_codes"].shape == (6, 10, 259)
    assert aux["sensors"].numel() == int(aux["sensor_mask"].sum())
    assert aux["profiles"].numel() == int((aux["profile_mask"] & inputs.profiles.isfinite()).sum())
    with (first / "panel.pt").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        runner.m_fit.verified(first, cfg)
