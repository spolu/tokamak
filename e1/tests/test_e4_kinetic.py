"""CPU checks for the E4-C arm, sparse stream and one-shot continuation contracts."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import e4_kinetic as exp
from forecast import data, e5_probe, e5_run, exports, model, relative, startup, training
from forecast import kinetic_data as kd


def test_scope_and_shapes():
    with torch.device("meta"):
        net = exp.build(exp.N)
        assert net(
            torch.empty(4, 8, 9, 36, 24, 16),
            torch.empty(4, 11, 36, 24, 16),
            torch.empty(4, 3),
            torch.empty(4, 196, 36, 24, 16),
        ).shape == (4, 9, 36, 24, 16)
        assert sum(p.numel() for p in net.parameters()) == 28_902_696
    assert list(sum(exp.DEVICES.values(), ())) == list(range(8))
    for arm in exp.ARMS:
        plan = exp.schedule(arm)
        assert plan.batch * plan.updates == 640_000 and plan.warmup == 1600
        assert plan.select_at[-1] == 80_000 and len(plan.select_at) == 8
        assert plan.history == 8 and not plan.startup_mix
        assert exp.rank_slice(arm, 1) == slice(4, 8)
    with pytest.raises(ValueError):
        exp.schedule("xl-c8-base")


def test_projections_preserve_common_predictions_and_gate_gradients():
    torch.manual_seed(17)
    base = model.AxialT(grid=(4, 2, 2), history=8, width=16, depth=1, heads=2)
    base.variant = "fixture"
    net = exp.Initial(base)
    hist, g, c = torch.randn(2, 8, 9, 4, 2, 2), torch.randn(2, 11, 4, 2, 2), torch.randn(2, 3)
    side = torch.randn(2, 196, 4, 2, 2)
    target = torch.randn(2, 1, 9, 4, 2, 2)
    expected = base(hist, g, c)
    for arm in exp.ARMS:
        inputs = torch.zeros_like(side)
        for name in exp.SIDE[arm]:
            sl = kd.SLICES[name]
            inputs[:, sl] = side[:, sl]
        net.zero_grad(set_to_none=True)
        assert torch.equal(net(hist, g, c, inputs), expected)
        loss = exp.one_step(net, hist, g, c, inputs, target)
        assert torch.equal(loss, relative.relative_l2(expected, target[:, 0]))
        loss.backward()
        gradients = net.side.weight.grad.view(16, 196, 8)
        for name, sl in kd.SLICES.items():
            assert bool(gradients[:, sl].abs().sum()) == (name in exp.SIDE[arm])
    with pytest.raises(ValueError):
        exp.one_step(net, hist, g, c, side, target, recompute=True)


def test_sampler_replay_uses_native_ids():
    plan = exp.schedule(exp.M)
    sizes = [521, 525, 526, 527]
    rng = np.random.default_rng(plan.seed)
    for _ in range(20):
        before = deepcopy(rng.bit_generator.state)
        ids, targets = exp.draw_batch(rng, sizes, 8)
        assert all(
            1 <= t < sizes[i] and (t - 1) % 5 == 0 for i, t in zip(ids, targets, strict=True)
        )
        reference = np.random.default_rng(42)
        startup.restore_sampler(reference, None, before)
        expected = [list(range(1, n, 5)) for n in sizes]
        chosen, y = [], []
        for _ in range(2):
            half = reference.integers(len(sizes), size=4).tolist()
            chosen.extend(half)
            y.extend(reference.choice(expected[i]) for i in half)
        assert (ids, targets) == (chosen, y)
    with pytest.raises(ValueError):
        exp.draw_batch(rng, sizes, 8, extra=rng)


def test_kinetic_clock_checks_revision_and_coincidence():
    core = {
        "frame": list(range(21)),
        "time_s": [i * 2e-6 for i in range(21)],
        "revision": [data.REVISIONS[0]] * 21,
    }
    info = {key: value[::5] for key, value in core.items()} | {"species": ["elc", "ion"]}
    assert kd.kinetic_clock(core, core, info) == [0, 5, 10, 15]
    for key, value in (("frame", 9), ("time_s", 2.01e-5), ("revision", data.REVISIONS[1])):
        wrong = deepcopy(info)
        wrong[key][2] = value
        with pytest.raises(ValueError):
            kd.kinetic_clock(core, core, wrong)


def test_native_kinetic_order_and_training_statistics(monkeypatch, tmp_path):
    grid = (2, 2, 2)
    monkeypatch.setattr(data, "GRID", grid)
    rng = np.random.default_rng(17)
    raw = rng.normal(size=(6, 2, *grid, 12, 8)).astype("<f4")
    extra = rng.normal(size=(26, 22, *grid)).astype("<f4")
    for component in ("kinetic", "extended"):
        (tmp_path / component).mkdir()
    np.save(tmp_path / kd.EXTRA[1], raw)
    np.save(tmp_path / "extended/fields.npy", extra)
    t = [0, 5, 10, 15, 20]
    parts = list(kd.blocks(tmp_path, [5, 6, 18, 19], 6, t, lambda: None))
    k = np.concatenate([v[2] for v in parts])
    m = np.concatenate([v[1] for v in parts])
    np.testing.assert_array_equal(k[3, 96 + 5 * 8 + 2], raw[3, 1, ..., 5, 2])
    np.testing.assert_array_equal(m[1, 2], extra[5, 18])
    transforms = kd.merge([kd.moments(parts[:1]), kd.moments(parts[1:])])
    for key, arr in (("m3", m), ("kinetic", k)):
        np.testing.assert_allclose(transforms[key].mean, arr.astype("f8").mean((0, 2, 3, 4)))
        np.testing.assert_allclose(transforms[key].std, arr.astype("f8").std((0, 2, 3, 4)))
    with pytest.raises(ValueError):
        kd.merge([(10, np.ones(196), np.zeros(196))])


@pytest.mark.parametrize("arm", exp.ARMS)
def test_host_reads_only_assigned_side_and_pads_3d_only(arm, monkeypatch, tmp_path):
    grid = (2, 2, 2)
    monkeypatch.setattr(data, "GRID", grid)
    n = 141
    origins = [list(range(0, n - 1, 5))] * 2
    (tmp_path / "origins.json").write_text(json.dumps(origins))
    np.savez(tmp_path / "static.npz", sizes=[n, n], geo=np.arange(2), ctrl=np.arange(2))
    values = np.arange(1, 2 * n + 1, dtype="<f4")[:, None, None, None, None]
    np.save(tmp_path / "frames.npy", np.broadcast_to(values, (2 * n, 9, *grid)))
    for key in exp.SIDE[arm]:
        length = 2 * len(origins[0])
        np.save(
            tmp_path / (key + ".npy"),
            np.broadcast_to(values[:length], (length, kd.WIDTHS[key], *grid)),
        )
    host = exp.Host(tmp_path, torch.device("cpu"), arm, None)
    host.buffers[9] = torch.empty(9, 9, *grid)
    host.check(0, 1, lambda: None)
    h, g, c, side, y = host.batch([1], [6])
    assert h[0, :, 0, 0, 0, 0].tolist() == [0, 0, *range(n + 1, n + 7)]
    assert c.item() == g.item() == 1 and (y == n + 7).all()
    for key, sl in kd.SLICES.items():
        assert (side[:, sl] == (30 if key in exp.SIDE[arm] else 0)).all()
    assert host.targets(0, 4, True).tolist() == list(range(36, n - 3, 5))
    assert len(set(host.targets(0, 1, False))) == 16
    with pytest.raises(ValueError):
        host.side([0], [1])
    with pytest.raises(ValueError):
        host.side([0], [140])


class First(nn.Module):
    def forward(self, history, geo, ctrl, side):
        return history[:, -1] + side


class Next(nn.Module):
    def forward(self, history, geo, ctrl):
        return history[:, -1] + 1


def test_side_is_consumed_once_and_never_refreshed():
    start = First().eval()
    start.endpoint = ("test", "hash")
    common = Next().eval()
    h = torch.zeros(1, 8, 1)
    g = c = torch.tensor([0])
    side = torch.tensor([7])
    out = list(exp.forecast(start, common, h, g, c, side, 4))
    assert [x.item() for x in out] == [7, 8, 9, 10]
    once = exp.Once(start, common, side)
    for j in range(15):
        y = once(h, g, c)
        assert y.item() == j + 7
        h = torch.cat((h[:, 1:], y[:, None]), 1)


def test_shifted_warm_does_not_truncate_cold():
    net = First().eval()
    net.endpoint = ("test", "hash")
    calls = []
    host = SimpleNamespace(
        sizes=[559],
        origins=[list(range(0, 558, 5))],
        frozen=Next().eval(),
        side=lambda ids, times: calls.append((ids, times)),
    )
    from dataclasses import make_dataclass

    names = ("frame", "time_s", "revision", "fields")
    run = make_dataclass("Record", names)(*[np.arange(559)] * 4)
    _, _, trimmed = exp.initialize(net, host, 0, run)
    assert len(run.frame) == 559 and len(trimmed.fields) == 556
    assert calls == [([0], [0]), ([0], [455])]


def test_score_sparse_origins_and_reuse_buffers(monkeypatch, tmp_path):
    grid = (2, 2, 2)
    monkeypatch.setattr(data, "GRID", grid)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(e5_run, "gather", lambda rows, cases: rows)
    # The last incomplete batch has length one, like the subsequent FP32 warm start.
    n = 120
    origins = list(range(0, n - 1, 5))
    (tmp_path / "origins.json").write_text(json.dumps([origins]))
    np.savez(tmp_path / "static.npz", sizes=[n], geo=np.arange(1), ctrl=np.arange(1))
    values = np.arange(n, dtype="<f4")[:, None, None, None, None]
    np.save(tmp_path / "frames.npy", np.broadcast_to(values, (n, 9, *grid)))
    np.save(tmp_path / "m3.npy", np.ones((len(origins), 4, *grid), dtype="<f4"))
    host = exp.Host(tmp_path, torch.device("cpu"), exp.M, Next().eval())

    class Predictor(nn.Module):
        def forward(self, history, geo, ctrl, side):
            return history[:, -1] + side[:, :1]

    for h in (1, 4):
        for size in (1, 8):
            length = (8 + h) * size
            host.buffers[length] = torch.empty(length, 9, *grid)
        scores = exp.evaluate(
            Predictor(),
            host,
            [SimpleNamespace(sid="fixture")],
            tmp_path,
            None,
            ["marker"],
            lambda: None,
            horizon=h,
            full=True,
        )
        assert scores["mse"] == 0 and scores["origins"] == 17
        assert scores["lead_mse"] == [0] * h
        assert host.side([0], [0])[0, 0].mean() == 1


def test_control_is_pinned():
    tr = {key: {} for key in ("fields", "geometry", "controls")}
    ident = {
        "settings": {"run": "xl-c8-base"},
        "revision": kd.REFERENCE,
        "history": 8,
        "split": exports.PIN,
        "panel": "train220",
        "field_order": data.FIELDS,
        "inputs": ["m"],
        "transforms": tr,
    }
    state = {
        "identity": ident,
        "run": "xl-c8-base",
        "step": 400000,
        "scheduler": {"last_epoch": 400000},
    }
    scales = dict(panel="train220", markers=["m"], **tr)
    info = {
        "identity_sha256": hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    }
    kd.check_control(state, info, scales)
    with pytest.raises(ValueError):
        kd.check_control(state | {"step": 200000}, info, scales)
    with pytest.raises(ValueError):
        kd.check_control(state, info, scales | {"markers": ["z"]})


def test_binding_does_not_change_dense_defaults(monkeypatch):
    for module in (e5_run, e5_probe, training):
        monkeypatch.setattr(module, "rollout_loss", model.rollout_loss)
    for module in (e5_run, e5_probe):
        monkeypatch.setattr(module, "e5", exp.e5)
    exp.bind()
    for arm in exp.ARMS:
        assert len(set(e5_run.artifacts(arm))) == 254
    for module in (e5_run, e5_probe, training):
        assert module.rollout_loss is exp.one_step
    with pytest.raises(ValueError):
        exp.bind()
