import json
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

import e5_scale as scale
import m_overlap
import xxl_parity
from forecast import big, e5_inputs, e5_probe, e5_run, model, startup, training
from forecast.realizability import Realizability


def test_roster_and_schedule():
    panel = scale.Panel()
    assert scale.RUNS == ("scale-l", "scale-xl")
    assert panel.groups == (scale.RUNS,) and tuple(panel.RUNS) == scale.RUNS
    assert panel.DEVICES == {"scale-l": (0, 1, 2, 3), "scale-xl": (4, 5, 6, 7)}
    assert scale.Panel(ranks=2).DEVICES == {"scale-l": (0, 1), "scale-xl": (4, 5)}
    assert panel.DETERMINISTIC and not panel.SEQUENTIAL
    assert panel.STOP == m_overlap.Panel(m_overlap.DF).STOP
    for run in scale.RUNS:
        plan = panel.schedule(run)
        assert plan == scale.schedule(run) == m_overlap.schedule("mo-d")
        assert (plan.history, plan.batch, plan.horizon, plan.seed) == (4, 8, 1, 17)
        assert plan.initialization == "scratch" and plan.parent_sha256 is None
        assert plan.startup_mix and plan.updates * plan.batch == 3_200_000
        assert panel.RUNS[run] == (run, 3_200_000)
        assert scale.WEIGHTS[run] == 1.0 and scale.policy(run) == m_overlap.policy("mo-d")
    for ranks in (1, 3, 8, 2.0, True):
        with pytest.raises(ValueError):
            scale.Panel(ranks=ranks)
    for fn in (scale.schedule, scale.grid, scale.policy, scale.build, panel.schedule, panel.build):
        with pytest.raises(ValueError):
            fn("mo-d")


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("run", scale.RUNS)
def test_probe_and_training_slices_match_mo_d_draws(run, ranks):
    panel = scale.Panel(ranks=ranks)
    plan = panel.schedule(run)
    sizes = list(range(120, 340))
    rng, extra = startup.streams(plan)
    ref, mix = startup.streams(m_overlap.schedule("mo-d"))
    for _ in range(16):
        batch = startup.draw_batch(rng, sizes, plan.batch, extra=extra)
        assert batch == startup.draw_batch(ref, sizes, 8, extra=mix)
        for rank in range(ranks):
            sl = panel.rank_slice(run, rank)
            assert sl == slice(rank * 8 // ranks, (rank + 1) * 8 // ranks)
            assert (batch[0][sl], batch[1][sl]) == e5_probe.partition(batch, ranks, rank, 8)
    for rank in (-1, ranks, True):
        with pytest.raises(ValueError):
            panel.rank_slice(run, rank)


@pytest.fixture
def scales():
    info = {"markers": ["test"] * 220}
    for key, n in [("fields", 9), ("geometry", 11), ("controls", 3)]:
        info[key] = {"mean": [0] * n, "std": [1] * n, "constant": [False] * n}
    return info


@pytest.mark.parametrize(
    "run,size,width,count", [("scale-l", "l", 320, 9_711_752), ("scale-xl", "xl", 544, 28_049_704)]
)
def test_seeded_big_model_and_identity(run, size, width, count, scales):
    panel = scale.Panel()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net = panel.build(run)
        torch.manual_seed(17)
        ref = big.build(size, history=4).state_dict()
    assert net.state_dict().keys() == ref.keys()
    assert all(torch.equal(value, ref[k]) for k, value in net.state_dict().items())
    assert sum(p.numel() for p in net.parameters()) == panel.PARAMETERS[run] == count
    assert net.patch == panel.PATCHES[run] == (2, 2, 2)
    assert net.tokens == scale.grid(run) == (18, 12, 8)
    assert net.stripe_diagnostics and not hasattr(net, "overlap_disagreement")
    identity = training.contract(
        net, e5_inputs.restore_scales(scales), revision="test", settings={}
    )
    assert identity["history"] == 4
    assert identity["model"] == {
        "grid": (36, 24, 16),
        "width": width,
        "heads": width // 32,
        "depth": 6,
        "variant": "faft-zero",
    }


@pytest.fixture
def bindings(monkeypatch):
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", module.e5)
    for module in (e5_probe, e5_run, training):
        monkeypatch.setattr(module, "rollout_loss", module.rollout_loss)


def test_parent_bind_and_scale_guard(bindings, scales):
    panel = scale.Panel()
    scales["markers"].pop()
    path = Mock(read_bytes=lambda: json.dumps(scales).encode())
    with pytest.raises(ValueError, match="training scales"):
        panel.bind("scale-l", scales_path=path)
    panel.bind()
    assert e5_probe.e5 is e5_run.e5 is panel and panel.lane is None
    assert (
        e5_probe.rollout_loss is training.rollout_loss is e5_run.rollout_loss is model.rollout_loss
    )
    for run in scale.RUNS:
        assert len(set(e5_run.artifacts(run))) == 958
    with pytest.raises(ValueError):
        panel.bind()


@pytest.mark.parametrize("run", scale.RUNS)
@pytest.mark.parametrize("ranks", [2, 4])
def test_lane_binds_mo_d_for_parity_probe_and_training(run, ranks, bindings, scales, monkeypatch):
    panel = scale.Panel(ranks=ranks)
    path = Mock(read_bytes=lambda: json.dumps(scales).encode())
    panel.bind(run, scales_path=path)
    assert xxl_parity.e5_probe.e5 is e5_probe.e5 is e5_run.e5 is panel
    assert panel.OVERLAP_POLICY == m_overlap.policy("mo-d")
    assert panel.OBJECTIVE == panel.LOSSES[run] == scale.LOSSES[run] == "mse+realizability"
    loss = e5_probe.rollout_loss
    assert loss is training.rollout_loss is e5_run.rollout_loss
    assert isinstance(loss, Realizability) and loss.weight == 1.0
    assert loss.policy() == panel.OVERLAP_POLICY["penalty"]
    other = next(name for name in scale.RUNS if name != run)
    with pytest.raises(ValueError):
        panel.build(other)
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
    monkeypatch.setattr(e5_run.dist, "all_reduce", lambda value: value.mul_(ranks))
    monkeypatch.setattr(e5_run.dist, "get_world_size", lambda: ranks)
    opt = Mock(zero_grad=net.zero_grad)
    assert e5_probe.gradient(net, batch, False)[0].item() == expected
    assert e5_probe.update(net, opt, batch, bf16=True)[0] == expected
    assert e5_run.update(net, opt, batch)[0] == expected
