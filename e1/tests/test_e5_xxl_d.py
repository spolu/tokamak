import json
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

import e5_xxl_d as xxl_d
import m_overlap
from forecast import e5, e5_inputs, e5_probe, e5_run, exports, model, startup, training
from forecast.realizability import Realizability


def test_runs_and_independent_cosines():
    assert xxl_d.RUNS == ("xxd-32", "xxd-16")
    full, half = map(xxl_d.schedule, xxl_d.RUNS)
    assert full == m_overlap.schedule("mo-d")
    assert (full.updates, full.warmup, full.recover_every) == (400_000, 8_000, 10_000)
    assert (full.history, full.batch, full.horizon, full.seed) == (4, 8, 1, 17)
    assert full.startup_mix and full.initialization == "scratch" and full.parent_sha256 is None
    assert half == replace(full, updates=200_000, warmup=4_000, select_at=full.select_at[:4])
    for plan in (full, half):
        assert plan.select_at == tuple(range(50_000, plan.updates + 1, 50_000))
        assert plan.multiplier(plan.warmup - 1) == 1.0
        assert plan.multiplier(plan.updates - 1) == 0.1
    assert full.multiplier(half.updates - 1) > 0.5


@pytest.mark.parametrize("run,targets", [("xxd-32", 3_200_000), ("xxd-16", 1_600_000)])
def test_singleton_panel_and_rank_slices(run, targets):
    panel = xxl_d.Panel(run)
    assert panel.groups == ((run,),)
    assert panel.RUNS == {run: (run, targets)}
    assert panel.DEVICES == {run: tuple(range(8))}
    assert panel.DETERMINISTIC and panel.SEQUENTIAL and panel.STOP == e5.STOP
    plan = panel.schedule(run)
    assert plan == xxl_d.schedule(run) and plan.updates * plan.batch == targets
    rng, extra = startup.streams(plan)
    ref, mix = startup.streams(m_overlap.schedule("mo-d"))
    sizes = list(range(120, 340))
    for _ in range(16):
        draw = startup.draw_batch(rng, sizes, plan.batch, extra=extra)
        assert draw == startup.draw_batch(ref, sizes, 8, extra=mix)
        for rank in range(8):
            sl = panel.rank_slice(run, rank)
            assert sl == slice(rank, rank + 1)
            assert (draw[0][sl], draw[1][sl]) == e5_probe.partition(draw, 8, rank, 8)
    for rank in (-1, 8, True, 1.0):
        with pytest.raises(ValueError):
            panel.rank_slice(run, rank)


def test_reject_unknown_and_unassigned_runs():
    with pytest.raises(TypeError):
        xxl_d.Panel()
    for fn in (xxl_d.Panel, xxl_d.schedule, xxl_d.grid, xxl_d.policy, xxl_d.build):
        for invalid in (None, "xxl", "mo-d", "xxd-8"):
            with pytest.raises(ValueError):
                fn(invalid)
    panel = xxl_d.Panel("xxd-16")
    for fn in (panel.schedule, panel.build, panel.bind):
        with pytest.raises(ValueError):
            fn("xxd-32")
    with pytest.raises(ValueError):
        panel.rank_slice("xxd-32", 0)


@pytest.fixture
def scales():
    info = {"markers": ["test"] * 220}
    for key, n in [("fields", 9), ("geometry", 11), ("controls", 3)]:
        info[key] = {"mean": [0] * n, "std": [1] * n, "constant": [False] * n}
    return info


@pytest.mark.parametrize("run", xxl_d.RUNS)
def test_historical_xxl_initialization_and_identity(run, scales):
    panel = xxl_d.Panel(run)
    digests = panel.initial_digests()
    assert digests[run] == digests["xxl"]
    with torch.device("meta"):
        net = panel.build(run)
    assert sum(p.numel() for p in net.parameters()) == panel.PARAMETERS[run] == 95_958_088
    assert net.patch == panel.PATCHES[run] == (2, 2, 2)
    assert net.tokens == xxl_d.grid(run) == (18, 12, 8)
    assert net.stripe_diagnostics and not hasattr(net, "overlap_disagreement")
    identity = training.contract(
        net, e5_inputs.restore_scales(scales), revision="test", settings={}
    )
    assert identity["history"] == 4
    assert identity["model"] == {
        "grid": (36, 24, 16),
        "width": 1024,
        "heads": 32,
        "depth": 6,
        "variant": "faft-zero",
    }


@pytest.fixture
def bindings(monkeypatch):
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", module.e5)
    for module in (e5_probe, e5_run, training):
        monkeypatch.setattr(module, "rollout_loss", module.rollout_loss)


@pytest.mark.parametrize("run,count", [("xxd-32", 958), ("xxd-16", 514)])
def test_parent_binding_and_artifact_roster(run, count, bindings):
    panel = xxl_d.Panel(run)
    panel.bind()
    assert e5_probe.e5 is e5_run.e5 is panel and panel.lane is None
    assert (
        e5_probe.rollout_loss is training.rollout_loss is e5_run.rollout_loss is model.rollout_loss
    )
    end = panel.schedule(run).updates
    expected = {
        "identity.json",
        "selection.json",
        "curves.csv",
        "terminal_train.json",
        "physics.json",
    }
    expected.update(f"updates/{i:06}.csv" for i in range(500, end + 1, 500))
    expected.update(f"monitor/{i:06}.json" for i in range(0, end + 1, 10_000))
    expected.update(f"recover/{i:06}.pt" for i in range(10_000, end + 1, 10_000))
    expected.update(f"scores/{i:06}.json" for i in range(50_000, end + 1, 50_000))
    for case in exports.cohort("validation"):
        expected.update(f"{kind}/{case.sid}.npz" for kind in ("warm", "cold", "metrics"))
        expected.add(f"physics/{case.sid}.json")
    paths = list(e5_run.artifacts(run))
    assert len(paths) == len(expected) == count and set(paths) == expected
    with pytest.raises(ValueError):
        list(e5_run.artifacts(run, end + 50_000))
    with pytest.raises(ValueError):
        panel.bind()


@pytest.mark.parametrize("run", xxl_d.RUNS)
def test_bind_mo_d_probe_and_production_loss(run, bindings, scales, monkeypatch):
    panel = xxl_d.Panel(run)
    path = Mock(read_bytes=lambda: json.dumps(scales).encode())
    marker = scales["markers"].pop()
    with pytest.raises(ValueError, match="training scales"):
        panel.bind(run, scales_path=path)
    scales["markers"].append(marker)
    panel.bind(run, scales_path=path)
    assert e5_probe.e5 is e5_run.e5 is panel and panel.lane == run and panel.SEQUENTIAL
    assert panel.OVERLAP_POLICY == xxl_d.policy(run) == m_overlap.policy("mo-d")
    assert panel.OBJECTIVE == panel.LOSSES[run] == xxl_d.LOSSES[run] == "mse+realizability"
    loss = e5_probe.rollout_loss
    assert loss is training.rollout_loss is e5_run.rollout_loss
    assert isinstance(loss, Realizability) and loss.weight == xxl_d.WEIGHTS[run] == 1.0
    assert loss.policy() == panel.OVERLAP_POLICY["penalty"]
    with pytest.raises(ValueError):
        panel.bind(run, scales_path=path)

    class Constant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pred = torch.nn.Parameter(-torch.ones(1, 9, 1, 1, 1))

        def forward(self, history, geometry, controls):
            return self.pred

    net = Constant()
    batch = (torch.zeros(1, 4, 9, 1, 1, 1), None, None, net.pred.detach()[:, None])
    expected = loss.penalty(net.pred).item()
    assert expected > 0 and model.rollout_loss(net, *batch).item() == 0
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(e5_run.dist, "all_reduce", lambda value: value.mul_(8))
    monkeypatch.setattr(e5_run.dist, "get_world_size", lambda: 8)
    opt = Mock(zero_grad=net.zero_grad)
    assert e5_probe.gradient(net, batch, False)[0].item() == expected
    assert e5_probe.update(net, opt, batch, bf16=True)[0] == expected
    assert e5_run.update(net, opt, batch)[0] == expected
