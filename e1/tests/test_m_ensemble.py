"""CPU-only synthetic M222 contracts, precision, coverage and retained failures."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch

import m_ensemble as ensemble
from forecast import data, e5_probe, e5_run, exports, stats


class Tiny(torch.nn.Module):
    history = 4
    patch = (2, 2, 2)
    tokens = (18, 12, 8)

    def __init__(self, value=1.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(float(value)))
        self.register_buffer("constant", torch.ones(1), persistent=False)
        self.seen = []

    def forward(self, history, geo, ctrl):
        self.seen.append(history.clone())
        y = history[:, -1] * self.weight.square() + geo[:, :1] + ctrl[:, :1, None, None, None]
        if torch.is_autocast_enabled("cpu"):
            return y.bfloat16()
        return y


def guard():
    pass


def test_restore_and_endpoint(monkeypatch):
    root = Path("inputs")
    panel = root / "panel"
    files = {
        panel / "scales.json": json.dumps({"markers": ["s"] * 220}).encode(),
        panel / "persistence.json": b"{}",
        panel / "calibration.json": b"{}",
    }

    def digest(path):
        return hashlib.sha256(files[path]).hexdigest()

    def contract(model, scales, *, revision, settings):
        return {"revision": revision, "settings": settings, "history": model.history}

    pin = {"members": {}}
    for i, (letter, name) in enumerate(ensemble.MEMBERS.items(), 1):
        folder = root / "members" / letter
        cfg = {
            "run": name,
            "history": 4,
            "patch": [2, 2, 2],
            "token_grid": [18, 12, 8],
            "batch": 8,
            "horizon": 1,
            "updates": 400000,
            "world": 2,
            "devices": [0, 1],
            "bf16": True,
            "deterministic": ensemble.e5_repeat.policy(),
            "train_ids": [c.sid for c in ensemble.e5_panel.training()],
            "validation_markers": ["v"] * 16,
            "proofs": {
                "draws.json": letter,
                "cache/scales.json": digest(panel / "scales.json"),
                "cache/persistence.json": digest(panel / "persistence.json"),
                "calibration.json": digest(panel / "calibration.json"),
            },
        }
        identity = contract(Tiny(), None, revision=letter, settings=cfg)
        files[folder / "identity.json"] = json.dumps(identity).encode()
        state = {
            "identity": identity,
            "world": 2,
            "states": [(), ()],
            "run": name,
            "step": 400000,
            "scheduler": {"last_epoch": 400000},
            "draw_sha256": "draws",
            "sampler": {"base": 17},
            "model": Tiny(i).state_dict(),
        }
        buffer = BytesIO()
        torch.save(state, buffer)
        files[folder / "400000.pt"] = buffer.getvalue()
        pin["members"][letter] = {
            "run": name,
            "revision": letter,
            "sha256": digest(folder / "400000.pt"),
            "identity": digest(folder / "identity.json"),
        }
    load = torch.load
    monkeypatch.setattr(ensemble.m_patch, "build", lambda size: Tiny())
    monkeypatch.setattr(ensemble.training, "contract", contract)
    monkeypatch.setattr(
        ensemble.e5_inputs,
        "restore_scales",
        lambda info: stats.Scales("train220", tuple(info["markers"]), None, None, None),
    )
    monkeypatch.setattr(exports, "digest", digest)
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: files[p] if p in files else read(p))
    monkeypatch.setattr(torch, "load", lambda path, **kw: load(BytesIO(files[path]), **kw))

    def restore():
        return ensemble.restore(root, pin, torch.device("cpu"), guard)[0]

    models = restore()
    assert tuple(models) == ensemble.RUNS
    assert len({model.endpoint[1] for model in models.values()}) == 6
    for run, model in models.items():
        assert not model.training and model.endpoint == (run, ensemble.endpoint(run, pin))
    assert [models[f"weights-{k}"].weight.item() for k in ensemble.GROUPS] == [1.5, 2.5, 2.5]
    assert len({p.data_ptr() for model in models.values() for p in model.parameters()}) == 11
    files[panel / "calibration.json"] = b"{ }"
    with pytest.raises(ValueError, match="panel"):
        restore()
    files[panel / "calibration.json"] = b"{}"
    pin["members"]["I"]["sha256"] = "changed"
    for name in ensemble.RUNS:
        assert (ensemble.endpoint(name, pin) != models[name].endpoint[1]) == name.endswith("AFID")
    with pytest.raises(ValueError, match="pin"):
        restore()
    path = root / "members/I/400000.pt"
    state = load(BytesIO(files[path]), weights_only=True)
    buffer = BytesIO()
    torch.save(state | {"scheduler": {"last_epoch": 399999}}, buffer)
    files[path] = buffer.getvalue()
    pin["members"]["I"]["sha256"] = digest(path)
    with pytest.raises(ValueError, match="terminal"):
        restore()


def test_stepwise_shared_history_and_fp32_mean():
    a, d = Tiny(1), Tiny(1.005)
    model = ensemble.Stepwise([a, d]).eval()
    hist = torch.ones(1, 4, 9, 1, 1, 1)
    geo, ctrl = torch.zeros_like(hist[:, 0]), torch.zeros(1, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred = model(hist, geo, ctrl)
        model(torch.cat((hist[:, 1:], pred[:, None]), 1), geo, ctrl)
    expected = (1 + d.weight.square().bfloat16().float()) / 2
    assert pred.dtype == torch.float32 and (pred == expected).all()
    assert not torch.equal(pred, pred.bfloat16().float())
    assert torch.equal(a.seen[1], d.seen[1]) and torch.equal(a.seen[1][:, -1], pred)


def synthetic(n=45):
    rng = np.random.default_rng(42)
    run = data.Run(
        exports.cohort("validation")[0],
        np.arange(n),
        np.arange(n) * 2e-6,
        np.arange(n) > 36,
        rng.normal(size=(n, 9, 2, 2, 3)).astype("f4"),
        rng.normal(size=(11, 2, 2, 3)).astype("f4"),
        "v",
    )

    def transform(c):
        return stats.Transform(rng.normal(size=c), rng.uniform(1, 3, c), np.zeros(c, dtype=bool))

    scales = stats.Scales("train220", (), transform(9), transform(11), transform(3))
    model = Tiny(0.75).eval()
    model.endpoint = (ensemble.RUNS[0], "digest")
    model.validation_markers = ("v",) * 16
    return model, run, scales


def test_scores_match_frozen_evaluate_with_partial_batches(monkeypatch):
    model, run, scales = synthetic()
    actual = ensemble._scores(model, run, scales, guard)
    assert actual["failure"] == ""
    host = object.__new__(e5_probe.Host)
    host.device = torch.device("cpu")
    host.sizes = [len(run.frame)]
    host.geo = torch.from_numpy(scales.geometry.apply(run.geometry, 0))[None]
    host.ctrl = torch.from_numpy(scales.controls.apply(run.controls, 0))[None]
    host.frames = torch.from_numpy(scales.fields.apply(run.fields.astype("f8"), 1))
    host.buffers = {n: torch.empty(n, 9, 2, 2, 3) for n in (40, 25, 64, 16)}
    monkeypatch.setattr(data, "GRID", (2, 2, 3))
    monkeypatch.setattr(e5_run.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(e5_run.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(e5_run, "gather", lambda rows, cases: rows)
    monkeypatch.setattr(e5_run, "native", lambda *args: run)
    autocast = torch.autocast
    monkeypatch.setattr(torch, "autocast", lambda device, dtype: autocast("cpu", dtype=dtype))
    for key, horizon in (("validation", 1), ("four", 4)):
        reference = e5_run.evaluate(
            model, host, [run.case], None, scales, ("v",), guard, horizon=horizon, full=True
        )
        expected = reference["by_run"][0]
        assert actual[key]["errors"] == expected["errors"]
        assert actual[key]["origins"] == expected["origins"] == 14 - horizon
        if horizon == 1:
            np.testing.assert_equal(actual[key]["details"], expected["details"])


def test_nonfinite_h4_keeps_reset_and_stops_before_feedback():
    model, run, scales = synthetic()

    def fail_on_second_lead(module, args, prediction):
        if len(module.seen) == 4:  # Two reset batches, then two H4 calls.
            return torch.full_like(prediction, torch.inf)

    with model.register_forward_hook(fail_on_second_lead):
        result = ensemble._scores(model, run, scales, guard)
    assert len(model.seen) == 4 and result["validation"]["origins"] == 13
    assert result["four"] is None and result["failure"] == "H4: nonfinite prediction"


def test_probe_two_cases_per_rank(monkeypatch):
    model, run, scales = synthetic(135)
    models = {}
    for name in ensemble.RUNS:
        net = Tiny().eval()
        net.endpoint = name, name
        net.validation_markers = model.validation_markers
        models[name] = net
    monkeypatch.setattr(ensemble.inputs.Panel, "load", lambda *args: run)
    report = ensemble.probe(models, None, scales, 3, guard)
    assert report["cases"] == [c.sid for c in exports.cohort("validation")[3::8]]
    assert all(len(net.seen) == 8 for net in models.values())
    assert set(report["seconds_per_step"]) == set(models) and report["peak_bytes"] == 0
    json.dumps(report, allow_nan=False)


def test_evaluate_case_retains_failures_and_exact_inventory(monkeypatch):
    model, run, scales = synthetic()
    with torch.no_grad():
        model.weight.fill_(float("nan"))
    dest = Path("dest")
    saved = {}
    monkeypatch.setattr(ensemble.inputs.Panel, "load", lambda *args: run)
    monkeypatch.setattr(ensemble.runner, "save", saved.__setitem__)
    monkeypatch.setattr(ensemble.fit, "write_json", saved.__setitem__)
    for key in ("cold", "warm"):
        monkeypatch.setattr(ensemble.e5_replay, key, lambda *args: {"failure": "nonfinite"})
    geo = BytesIO()
    np.savez(geo, x=1)
    geo.seek(0)
    load = np.load
    monkeypatch.setattr(np, "load", lambda path, **kw: load(geo, **kw))
    monkeypatch.setattr(ensemble.e5_replay, "analyze", lambda *args: ({}, {"m": 1}))
    monkeypatch.setattr(
        ensemble.stripe, "diagnostic", lambda *args: ({"status": "incomplete"}, {"s": 2})
    )
    ensemble.evaluate_case(model, Path("inputs"), dest, scales, {}, run.case, guard)
    sid = run.case.sid
    assert len(saved) == 5
    for mode in ("cold", "warm"):
        assert saved[dest / mode / f"{sid}.npz"]["failure"] == "nonfinite"
    assert saved[dest / "metrics" / f"{sid}.npz"] == {"m": 1, "s": 2}
    assert saved[dest / "physics" / f"{sid}.json"] == {
        "checkpoint_sha256": "digest",
        "stripe": {"status": "incomplete"},
    }
    row = saved[dest / "scores" / f"{sid}.json"]
    assert row["validation"] is row["four"] is None
    assert row["sid"] == sid and row["sha256"] == "digest" and "nonfinite" in row["failure"]
    json.dumps(row, allow_nan=False)
