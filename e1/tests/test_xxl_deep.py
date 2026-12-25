"""Eight-rank controls, independent FP32 check, and imbalanced evaluation partition."""

import hashlib
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import xl_batch
import xxl_deep as deep
import xxl_norms
from forecast import e5, e5_probe, e5_run, model, startup, training


def test_exact_layout_and_matched_schedule():
    p = deep.schedule(deep.RUN)
    assert p == replace(e5.schedule("xxl-1.6m"), batch=8, peak_lr=3e-4 * math.sqrt(2))
    assert p == xl_batch.schedule(xl_batch.B8)
    assert p.batch * p.updates == 3_200_000
    assert p.updates == 400_000 and p.warmup == 8_000 and p.horizon == 1
    assert deep.DEVICES == {deep.RUN: tuple(range(8))}
    assert deep.STOP is e5.STOP
    with torch.device("meta"):
        net = deep.build(deep.SIZE)
        assert len(net.blocks) == 12 and net.variant == "faft-zero" and net.history == 4
        assert sum(p.numel() for p in net.parameters()) == deep.PARAMETERS[deep.SIZE] == 191_632_456
        for block in net.blocks:
            assert block.time.heads == 32 and block.time.out.out_features == 1024
            assert block.mix.binormal.groups == 16
    with pytest.raises(ValueError):
        deep.build("xxl")
    with pytest.raises(ValueError):
        deep.schedule("xxl-1.6m")
    for i in (-1, 8, True):
        with pytest.raises(ValueError):
            deep.rank_slice(deep.RUN, i)


def test_reassembles_every_ordered_draw(monkeypatch):
    rng = np.random.default_rng(17)
    draws = [startup.draw_batch(rng, [1024] * 220, 8) for _ in range(108)]
    parts = []
    for rank in range(8):
        sl = deep.rank_slice(deep.RUN, rank)
        local = [e5_probe.partition(b, 8, rank, 8) for b in draws]
        assert local == [(i[sl], t[sl]) for i, t in draws]
        assert all(len(i) == len(t) == 1 for i, t in local)
        parts.append(torch.tensor(local))

    def gather(out, local):
        torch.testing.assert_close(local, parts[0])
        out[:] = parts

    monkeypatch.setattr(e5_probe.dist, "all_gather", gather)
    expected = hashlib.sha256(np.array(draws, dtype="<i8").tobytes()).hexdigest()
    assert e5_probe.draw_hash(parts[0].tolist(), "cpu", 8, 8) == expected
    with pytest.raises(ValueError):
        e5_probe.partition(([0] * 4, [1] * 4), 8, 0)


def test_relative_reference_pairs_are_the_full_batch_gradient(monkeypatch):
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", e5)
    for module in (e5_probe, training, e5_run):
        monkeypatch.setattr(module, "rollout_loss", model.rollout_loss)
    deep.bind()
    with pytest.raises(ValueError):
        deep.bind()
    assert e5_probe.e5 is e5_run.e5 is deep
    assert training.rollout_loss is e5_run.rollout_loss is e5_probe.rollout_loss
    assert len(set(e5_run.artifacts(deep.RUN))) == 958
    torch.manual_seed(17)
    x = torch.randn(8, 4, 9, 2, 3, 5)
    y = torch.randn_like(x[:, :1])
    y *= torch.arange(1, 9)[:, None, None, None, None, None]

    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.factor = torch.nn.Parameter(torch.ones(9, 1, 1, 1))

        def forward(self, h, geo, ctrl):
            return h[:, -1] * self.factor

    net = Fixture()
    loss = xxl_norms.objective("relative", net(x, None, None), y[:, 0])
    expected = torch.autograd.grad(loss, net.factor)[0].flatten()
    draw = (list(range(8)), list(range(1, 9)))
    seen, partials = [], []

    def batch(ids, targets):
        assert targets == [i + 1 for i in ids]
        seen.extend(ids)
        return x[ids], None, None, y[ids]

    def reduce(tensor, dst):
        assert dst == 0
        if len(partials) >= 14:
            tensor.add_(torch.stack(partials[len(partials) % 2 :: 2]).sum(0))
        partials.append(tensor.clone())

    monkeypatch.setattr(e5_probe.dist, "reduce", reduce)
    for rank in reversed(range(8)):
        ref, grad = e5_probe.reference_pair(net, SimpleNamespace(batch=batch), draw, rank, "cpu")
        assert net.factor.grad is None
    assert sorted(seen) == list(range(8)) and len(partials) == 16
    torch.testing.assert_close(ref, loss.detach())
    torch.testing.assert_close(grad, expected)


@pytest.mark.parametrize("rank", [0, 7])
def test_uneven_probe_scores_each_of_220_runs_once(rank, monkeypatch):
    seen = []

    def batch(ids, targets, h):
        seen.append(ids[0])
        return torch.zeros(8, 4, 1), None, None, torch.ones(8, h, 1)

    def reduce(value):
        if value.dtype == torch.long:
            assert value.item() == len(range(rank, 220, 8)) * 80
            value.fill_(17600)

    class Net(torch.nn.Module):
        def forward(self, h, geo, ctrl):
            return h[:, 0]

    monkeypatch.setattr(e5_probe, "aligned_clock", lambda: 0.0)
    monkeypatch.setattr(e5_probe, "slowest", lambda start, device: 100.0)
    monkeypatch.setattr(e5_probe.dist, "all_reduce", reduce)
    monkeypatch.setattr(e5_probe.torch, "autocast", lambda *a, **k: torch.no_grad())
    host = SimpleNamespace(sizes=[80] * 220, device="cpu", batch=batch)
    assert e5_probe.score(Net(), host, rank, 8, lambda: None) == 176.0
    assert seen == [i for i in range(rank, 220, 8) for _ in range(4)]


def test_initial_digests_use_independent_seed_and_restore_cpu_rng(monkeypatch):
    def small(size):
        return torch.nn.Linear(8, 8 if size == deep.SIZE else 4)

    monkeypatch.setattr(e5, "build", small)
    monkeypatch.setattr(deep, "build", small)
    prior = torch.get_rng_state()
    values = deep.initial_digests()
    torch.testing.assert_close(torch.get_rng_state(), prior)
    assert values["xxl"] != values[deep.SIZE]
    for k in values:
        torch.manual_seed(17)
        raw = b"".join(p.detach().numpy().tobytes() for p in small(k).parameters())
        assert values[k] == hashlib.sha256(raw).hexdigest()
