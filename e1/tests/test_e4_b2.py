"""E4-B2: match the simple XL control, isolate M3 inputs, keep physics nine-field."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import e4_b2 as exp
import xl_start
from forecast import data, e4_fields, e5, e5_probe, e5_run, fit, model, moment13, training
from freerun import e4_replay

ARMS = e4_fields.ARMS
GRID = (2, 2, 2)


def test_match_c8_draw_schedule_and_projection_parameters():
    assert tuple(exp.DEVICES.values()) == ((0, 1), (2, 3), (4, 5), (6, 7))
    with torch.device("meta"):
        for run in exp.RUNS:
            assert exp.schedule(run) == xl_start.schedule("xl-c8-base")
            assert [exp.rank_slice(run, i) for i in range(2)] == [slice(0, 4), slice(4, 8)]
            net = exp.build(run)
            assert net.history == 8 and net.variant == "faft-zero" and len(net.blocks) == 6
            assert net.arm == ARMS[run]
            assert sum(p.numel() for p in net.parameters()) == exp.PARAMETERS[run]
    with pytest.raises(ValueError):
        exp.schedule("xl-c8-boost")


def tiny(run):
    torch.manual_seed(17)
    base = model.AxialT(grid=GRID, width=16, heads=2, depth=1, history=8)
    base.variant = "fixture"
    return exp.HigherXL(base, run)


def test_initial_common_predictions_and_shared_m3_rows():
    torch.manual_seed(17)
    base = model.AxialT(grid=GRID, width=16, heads=2, depth=1, history=8)
    common = torch.randn(2, 8, 9, *GRID)
    m3 = torch.randn(2, 8, 4, *GRID)
    geo, ctrl = torch.randn(2, 11, *GRID), torch.randn(2, 3)
    expected = base(common, geo, ctrl)
    predictions = {}
    for run, arm in ARMS.items():
        net = tiny(run)
        x = common
        if arm.feedback:
            x = torch.cat((common, m3[:, :, arm.start : arm.stop]), dim=2)
        pred = net(x, geo, ctrl)
        assert torch.equal(pred[:, :9], expected)
        predictions[run] = pred[:, 9:]
        if arm.feedback:
            assert torch.count_nonzero(net.extra_in.weight) == 0
        else:
            assert net.extra_in is None
            with pytest.raises(ValueError, match="inputs"):
                net(torch.cat((common, m3), dim=2), geo, ctrl)
    e, i, ei, aux = predictions.values()
    assert torch.equal(ei, aux) and torch.equal(torch.cat((e, i), dim=1), ei)


@pytest.mark.parametrize("run", ARMS)
def test_relative_l2_all_outputs_and_physical_pair_gradients(run):
    net = tiny(run)
    arm = net.arm
    x = torch.randn(8, 8, arm.inputs, *GRID)
    g, c = torch.randn(8, 11, *GRID), torch.randn(8, 3)
    y = torch.randn(8, 1, 9 + arm.count, *GRID)
    losses = []
    for rank in (0, 1):
        sl = exp.rank_slice(run, rank)
        losses.append(exp.one_step(net, x[sl], g[sl], c[sl], y[sl]))
    actual = torch.stack(losses).mean()
    pred, target = net(x, g, c), y[:, 0]
    ref = ((pred - target).flatten(2).norm(dim=2) / (target.flatten(2).norm(dim=2) + 1e-6)).mean()
    torch.testing.assert_close(actual, ref)
    actual.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.extra_out.weight.grad.norm() > 0
    if arm.feedback:
        assert net.extra_in.weight.grad.norm() > 0
    with pytest.raises(ValueError, match="C8 H1"):
        exp.one_step(net, x, g, c, y[:, :, :9])


def test_authenticated_packing_uses_only_training_scales(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "GRID", GRID)
    cache = e4_fields.Cache()
    labels = [[k, 0, moment13.UNITS] for k in reversed(moment13.M3)]
    index = {"fields_component_units": labels, "missing": []}
    rng = np.random.default_rng(16)
    sizes = [66, 75]
    cases = [SimpleNamespace(sid=str(i)) for i in range(2)]
    for label, offset in (("train220", 0), ("validation", 10)):
        folder = tmp_path / label
        folder.mkdir()
        cache.begin(folder, sizes)
        values = []
        for i, size in enumerate(sizes):
            path = folder / cases[i].sid
            (path / "extended").mkdir(parents=True)
            a = (rng.normal(size=(size, 4, *GRID)) + offset).astype("f4")
            np.save(path / "extended/fields.npy", a[:, ::-1])
            cache.add(path, index, sum(sizes[:i]), size)
            values.append(a.astype("f8"))
        cache.finish(label, cases, sizes, lambda: None, 2)
        raw = np.concatenate(values)
        if label == "train220":
            train = raw.swapaxes(0, 1).reshape(4, -1)
            mean, std = train.mean(1), train.std(1)
        np.testing.assert_allclose(cache.info["mean"], mean)
        np.testing.assert_allclose(cache.info["std"], std)
        expected = (raw - mean[:, None, None, None]) / std[:, None, None, None]
        np.testing.assert_allclose(np.load(folder / "m3.npy"), expected, atol=1e-6)
        for case, a in zip(cases, values, strict=True):
            diff = (np.diff(a[31:], axis=0) ** 2).mean((0, 2, 3, 4)) / std**2
            np.testing.assert_allclose(cache.info[label][case.sid], diff)


@pytest.mark.parametrize("run", ARMS)
def test_host_and_scoring_separate_history_from_targets(tmp_path, monkeypatch, run):
    monkeypatch.setattr(data, "GRID", GRID)
    arm = ARMS[run]
    folder = tmp_path / "train220"
    folder.mkdir()
    n = 66
    meta = {
        "fields": moment13.M3,
        "units": moment13.UNITS,
        "mean": [0] * 4,
        "std": [1] * 4,
        "cells": n * 8,
    }
    fit.write_json(tmp_path / "scales.json", {"m3": meta})
    np.savez(folder / "static.npz", sizes=[n], geo=np.zeros((1, 11, *GRID)), ctrl=np.zeros((1, 3)))
    values = np.arange(n * 13 * 8, dtype="f4").reshape(n, 13, *GRID) / 1000
    np.save(folder / "frames.npy", values[:, :9])
    np.save(folder / "m3.npy", values[:, 9:])
    host = exp.host(folder, torch.device("cpu"), run)
    assert json.loads(json.dumps(host.contract))["feedback"] == list(arm.contract["feedback"])
    for m in (9, 12, 72, 96):
        host.buffers[m] = torch.empty(m, 9, *GRID)
        for size in (m, m // 3, m // 9):
            host.buffers3[size] = torch.empty(size, 4, *GRID)
    e5_probe.check_startup(host, 0, 1, lambda: None)
    h, _, _, y = host.batch([0], [1], 4)
    assert h.shape[2] == arm.inputs and h[0, :-1].count_nonzero() == 0
    np.testing.assert_array_equal(y[0, :, 9:], values[1:5, 9 + arm.start : 9 + arm.stop])
    if arm.feedback:
        np.testing.assert_array_equal(h[0, -1, 9:], values[0, 9 + arm.start : 9 + arm.stop])
    pred = torch.zeros_like(y[:, 0])
    pred[:, 9:] = 83
    next_history = e5_probe.feedback(h, pred)
    assert torch.equal(next_history[:, -1], pred[:, : arm.inputs])

    # Deliberately bad M3 predictions must never enter common-field selection.
    class BadM3(torch.nn.Module):
        def forward(self, history, geo, ctrl):
            assert history.shape[2] == arm.inputs
            result = torch.zeros(len(history), 9 + arm.count, *GRID)
            result[:, 9:] = 1000
            return result

    monkeypatch.setattr(e5_run.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(e5_run.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(e5_run, "gather", lambda rows, cases: rows)
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: torch.no_grad())
    report = e5_run.evaluate(
        BadM3(),
        host,
        [SimpleNamespace(sid="a")],
        None,
        None,
        ["m"],
        lambda: None,
        horizon=4,
        full=False,
    )
    assert report["mse"] < 100
    row = report["by_run"][0]
    assert np.asarray(row["errors"]).shape == (4, 9)
    assert np.asarray(row["m3_errors"]).shape == (4, arm.count)
    assert np.min(row["m3_errors"]) > 900000


@pytest.mark.parametrize("run", ARMS)
def test_replay_preserves_auxiliary_failure_without_feedback(run):
    arm = ARMS[run]
    seen = []

    class Recorder(torch.nn.Module):
        grid = GRID

        def forward(self, history, geo, ctrl):
            seen.append(history.clone())
            y = torch.full((1, 9 + arm.count, *GRID), float(len(seen)))
            y[:, 9:] = 17 if len(seen) < 10 else 101
            return y

    net = Recorder().eval()
    net.arm = arm
    h = torch.zeros(8, arm.inputs, *GRID)
    h[-1] = -1
    out, reason = e4_replay.evolve(net, h, torch.zeros(1), torch.zeros(1), 20, lambda: None)
    assert reason == "runaway" and len(out) == len(seen) == 10
    assert (out[-1, 9:] == 101).all() and (out[-1, :9] == 10).all()
    assert seen[8][0, :, 0, 0, 0, 0].tolist() == list(range(1, 9))
    assert seen[8].shape[2] == arm.inputs
    if arm.feedback:
        assert (seen[8][:, :, 9:] == 17).all()
    else:
        assert (seen[8] != 17).all()


@pytest.mark.parametrize("run", ARMS)
def test_cold_and_warm_observations_and_first_fully_predicted_frame(run, tmp_path, monkeypatch):
    net = tiny(run).eval()
    arm = net.arm
    case = e4_replay.exports.cohort("validation")[0]
    net.endpoint = (run, "checkpoint")
    n = 145
    frame = np.arange(n)
    raw = np.broadcast_to(frame[:, None, None, None, None], (n, 9, *GRID)).astype("f4")
    sample = SimpleNamespace(
        fields=raw,
        geometry=np.zeros((11, *GRID)),
        controls=np.ones(3),
        frame=frame,
        time_s=frame * 2e-6,
        revision=np.full(n, "a"),
        case=case,
        marker_sha256="marker",
    )
    if arm.feedback:
        path = tmp_path / case.prefix / "extended"
        path.mkdir(parents=True)
        labels = [[k, 0, moment13.UNITS] for k in moment13.M3]
        fit.write_json(path / "index.json", {"fields_component_units": labels, "missing": []})
        np.save(path / "fields.npy", raw[:, :4] + np.arange(4)[None, :, None, None, None])
        net.m3_info = {
            "fields": moment13.M3,
            "units": moment13.UNITS,
            "mean": [1] * 4,
            "std": [2] * 4,
        }
    scale = SimpleNamespace(apply=lambda x, axis: x.astype("f4"))
    scales = SimpleNamespace(geometry=scale, controls=scale, fields=scale)
    panel = SimpleNamespace(scales=scales, validation=["marker"])
    monkeypatch.setattr(e4_replay.startup, "support", lambda *args: None)
    monkeypatch.setattr(e4_replay.inputs, "origin", lambda *args: n - 101)
    seen = []

    def step(history, g, c):
        seen.append(history.clone())
        return torch.full((1, 9 + arm.count, *GRID), 3.0)

    monkeypatch.setattr(net, "forward", step)
    records = e4_replay.predict(net, tmp_path, sample, panel, lambda: None)
    assert seen[0][0, :-1].count_nonzero() == 0
    assert (seen[8] == 3).all() and (seen[n - 1 + 8] == 3).all()
    assert seen[n - 1][0, :, 0, 0, 0, 0].tolist() == list(range(37, 45))
    if arm.feedback:
        assert seen[0][0, -1, 9, 0, 0, 0] == (arm.start - 1) / 2
        assert seen[n - 1][0, -1, 9, 0, 0, 0] == (44 + arm.start - 1) / 2
    for name, length in (("cold", n - 1), ("warm", 100)):
        assert records[name]["standardized"].shape == (length, 9, *GRID)
        assert records[name]["standardized_m3"].shape == (length, arm.count, *GRID)
        assert records[name]["frame"][-1] == n - 1 and not records[name]["failure"]


def test_initial_commitment_uses_actual_shared_and_m3_bytes():
    import hashlib

    net = tiny("e4-b2-ei")
    base, extra = exp.parts(net)
    initial = exp.fingerprint(net)
    assert initial == hashlib.sha256(base + extra).hexdigest()
    with torch.no_grad():
        net.extra_out.weight[0, 0] += 1
        assert exp.parts(net)[0] == base and exp.fingerprint(net) != initial
        net.extra_out.weight[0, 0].zero_()
        other = exp.fingerprint(net)
        net.encoder.weight[0, 0] += 1
        assert exp.parts(net)[0] != base and exp.fingerprint(net) != other


def test_probe_and_optimizer_use_the_same_arm_objective(monkeypatch):
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", e5)
    for module in (e5_probe, e5_run, training):
        monkeypatch.setattr(module, "rollout_loss", model.rollout_loss)
    exp.bind()
    assert e5_run.e5 is e5_probe.e5 is exp
    assert training.rollout_loss is e5_probe.rollout_loss is e5_run.rollout_loss is exp.one_step
    for run in exp.RUNS:
        assert len(set(e5_run.artifacts(run))) == 958
    with pytest.raises(ValueError, match="already bound"):
        exp.bind()
