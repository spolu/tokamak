"""Paired Deep XL: objective, rank layout, independent FP32 reference and draw recovery."""

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

import deep_xl as dx
import xl_start
from forecast import e5_inputs, e5_probe, e5_run, model, relative, startup, training


def test_width_depth_and_parameter_budget():
    with torch.device("meta"):
        net = dx.build(dx.SIZE)
    assert sum(p.numel() for p in net.parameters()) == dx.PARAMETERS[dx.SIZE] == 96_005_032
    assert len(list(net.parameters())) == 371
    assert len(net.blocks) == 12 and net.history == 8
    for block in net.blocks:
        assert block.time.heads == 23 and block.time.out.out_features == 736
        assert block.mlp[0].out_features == block.mlp[2].in_features == 2656
        assert block.mix.down.out_features == 384
    assert dx.DEVICES == {dx.MSE: (0, 1, 2, 3), dx.REL: (4, 5, 6, 7)}
    with pytest.raises(ValueError):
        dx.build("xxl")


@pytest.mark.parametrize("run", [dx.MSE, dx.REL])
def test_same_reweighted_b8_schedule_and_recovery(run, monkeypatch):
    cfg = dx.schedule(run)
    assert asdict(cfg) == asdict(xl_start.schedule("xl-c8-boost")) | {"mlp_width": 2656}
    assert cfg.batch * cfg.updates == 3_200_000
    with pytest.raises(ValueError):
        dx.rank_slice(run, 4)
    plan = replace(cfg, updates=24, recover_every=12, select_at=(12, 24))
    sizes = list(range(120, 340))
    gold = e5_inputs.serial(sizes, plan)
    rng, extra = startup.streams(plan)
    for step in (12, 24):
        draws = [startup.draw_batch(rng, sizes, 8, extra=extra) for _ in range(12)]
        parts = []
        for rank in range(4):
            sl = dx.rank_slice(run, rank)
            assert sl == slice(2 * rank, 2 * rank + 2)
            parts.append(torch.tensor([(ids[sl], t[sl]) for ids, t in draws]))

        def gather(out, local, parts=parts):
            torch.testing.assert_close(local, parts[0])
            out[:] = parts

        monkeypatch.setattr(e5_probe.dist, "all_gather", gather)
        entry = gold[str(step)]
        local = parts[0].tolist()
        e5_run.verify_draws(local, "cpu", 4, plan, rng, entry, extra=extra)
        with pytest.raises(ValueError, match="Sampler divergence"):
            e5_run.verify_draws(local, "cpu", 4, plan, rng, entry, extra=np.random.default_rng(42))
        parts[3][0, 1, 0] += 1
        with pytest.raises(ValueError, match="Sampler divergence"):
            e5_run.verify_draws(local, "cpu", 4, plan, rng, entry, extra=extra)


@pytest.mark.parametrize("run,other", [(dx.MSE, dx.REL), (dx.REL, dx.MSE)])
def test_rank_binding_and_loss(run, other, monkeypatch):
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", module.e5)
    for module in (e5_probe, e5_run, training):
        monkeypatch.setattr(module, "rollout_loss", model.rollout_loss)
    dx.bind(run)
    assert e5_run.e5 is e5_probe.e5
    assert e5_run.e5.OBJECTIVE == ("mse" if run == dx.MSE else "relative")
    assert len(list(e5_run.artifacts(run))) == 958
    with pytest.raises(ValueError, match="Wrong Deep XL loss"):
        e5_probe.e5.schedule(other)
    with pytest.raises(ValueError, match="already bound"):
        dx.bind(other)
    assert training.rollout_loss is e5_probe.rollout_loss is e5_run.rollout_loss
    hist = torch.randn(8, 8, 9, 2, 2, 2)
    truth = torch.randn_like(hist[:, :1])
    weight = torch.tensor(0.7, requires_grad=True)

    def predict(x, geo, ctrl):
        return x[:, -1] * weight

    pred = predict(hist, None, None)
    if run == dx.MSE:
        expected = (pred - truth[:, 0]).square().mean()
    else:
        expected = relative.relative_l2(pred, truth[:, 0])
    losses = []
    for rank in range(4):
        sl = dx.rank_slice(run, rank)
        losses.append(training.rollout_loss(predict, hist[sl], None, None, truth[sl]))
    actual = torch.stack(losses).mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, weight)[0], torch.autograd.grad(expected, weight)[0]
    )


def test_fp32_reference_uses_every_example_once(monkeypatch):
    draw = (list(range(8)), [1, 2, 3, 4, 5, 6, 7, 92])
    pairs = []
    sums = [torch.zeros(()), torch.zeros(2)]

    class Host:
        def batch(self, ids, targets):
            pairs.append((ids, targets))
            return ids, targets

    def gradient(net, batch, bf16):
        assert not bf16
        ids, targets = batch
        return torch.tensor(targets).float().mean(), torch.tensor([sum(ids), sum(targets)]) / 2

    def reduce(x, dst):
        assert dst == 0
        total = sums[x.ndim]
        total.add_(x)
        x.copy_(total)

    monkeypatch.setattr(e5_probe, "gradient", gradient)
    monkeypatch.setattr(e5_probe.dist, "reduce", reduce)
    net = torch.nn.Linear(1, 1)
    for rank in (3, 2, 1, 0):
        loss, grad = e5_probe.reference_pair(net, Host(), draw, rank, 4)
    assert pairs == [(draw[0][i::4], draw[1][i::4]) for i in (3, 2, 1, 0)]
    torch.testing.assert_close(grad, torch.tensor(draw).float().mean(1))
    torch.testing.assert_close(loss, grad[1])
