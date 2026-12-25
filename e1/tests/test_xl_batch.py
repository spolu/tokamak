"""XL batch comparison: loss, matched draw stream, rank split and sample accounting."""

import hashlib
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

import xl_batch as pair
from forecast import e5, e5_inputs, e5_probe, e5_run, model, startup, training


def test_two_complete_schedules_same_updates_not_same_examples():
    a, b = map(pair.schedule, pair.RUNS)
    assert a == e5.schedule("xl-1.6m")
    assert b == replace(a, batch=8, peak_lr=3e-4 * math.sqrt(2))
    assert b.warmup == 8000 and b.updates == 400_000
    assert b.select_at == tuple(range(50_000, 400_001, 50_000))
    assert b.multiplier(7999) == 1 and b.multiplier(399999) == 0.1
    assert [s.batch * s.updates for s in (a, b)] == [1_600_000, 3_200_000]
    assert sorted(i for group in pair.DEVICES.values() for i in group) == list(range(8))
    assert pair.STOP is e5.STOP
    with torch.device("meta"):
        net = pair.build("xl")
    assert sum(p.numel() for p in net.parameters()) == 28_049_704
    assert len(net.blocks) == 6 and net.history == 4 and net.variant == "faft-zero"
    with pytest.raises(ValueError):
        pair.build("xxl")
    with pytest.raises(ValueError):
        pair.schedule("xl-3.2m")


def test_b8_combines_consecutive_b4_draws_and_preserves_every_rng_boundary(monkeypatch):
    sizes = [61 + i for i in range(220)]
    base = replace(pair.schedule(pair.B4), updates=48, recover_every=12, select_at=(24, 48))
    wide = replace(pair.schedule(pair.B8), updates=24, recover_every=12, select_at=(12, 24))
    a = e5_inputs.serial(sizes, base)
    b = e5_inputs.serial(sizes, wide)
    rng = np.random.default_rng(17)
    total = hashlib.sha256()
    for step in (12, 24):
        original = np.array([startup.draw(rng, sizes) for _ in range(24)], dtype="<i8")
        for i in range(2):
            h = hashlib.sha256(original[i * 12 : i * 12 + 12].tobytes()).hexdigest()
            assert a[str(2 * step - 12 + i * 12)]["interval"] == h
        joined = np.concatenate([original[::2], original[1::2]], axis=2)
        total.update(joined.tobytes())
        assert total.hexdigest() == b[str(step)]["draw_sha256"]
        for key in (
            "sampler",
            "unique",
            "per_run",
            "padded_by_target",
            "padded_unique",
            "targets_4_to_31",
        ):
            assert a[str(2 * step)][key] == b[str(step)][key]
        # Exercise the actual probe's global fingerprint, including rank order.
        ranks = [torch.tensor(joined[:, :, pair.rank_slice(pair.B8, i)]) for i in range(4)]

        def gather(out, local, ranks=ranks):
            torch.testing.assert_close(local, ranks[0])
            out[:] = ranks

        monkeypatch.setattr(e5_probe.dist, "all_gather", gather)
        assert e5_probe.draw_hash(ranks[0].tolist(), "cpu", 4, 8) == b[str(step)]["interval"]
    with pytest.raises(ValueError):
        startup.draw_batch(rng, sizes, 16)


@pytest.mark.parametrize("run", pair.RUNS)
def test_first_production_checkpoint_at_10000_steps(run, monkeypatch):
    sizes = [530 + i for i in range(220)]
    plan = replace(pair.schedule(run), updates=10_000, select_at=(10_000,))
    reference = e5_inputs.serial(sizes, plan)["10000"]
    rng = np.random.default_rng(plan.seed)
    batches = np.array([startup.draw_batch(rng, sizes, plan.batch) for _ in range(10_000)])
    ranks = [torch.tensor(batches[:, :, pair.rank_slice(run, i)]) for i in range(4)]

    def gather(out, local):
        torch.testing.assert_close(local, ranks[0])
        out[:] = ranks

    monkeypatch.setattr(e5_probe.dist, "all_gather", gather)
    local = ranks[0].tolist()
    e5_run.verify_draws(local, "cpu", 4, plan, rng, reference)
    with pytest.raises(ValueError, match="Global draw shape"):
        e5_run.verify_draws(local, "cpu", 4, replace(plan, batch=12 - plan.batch), rng, reference)
    with pytest.raises(ValueError, match="Sampler divergence"):
        e5_run.verify_draws(local[:-1], "cpu", 4, plan, rng, reference)
    ranks[-1][-1, 1, -1] += 1
    with pytest.raises(ValueError, match="Sampler divergence"):
        e5_run.verify_draws(local, "cpu", 4, plan, rng, reference)


@pytest.mark.parametrize("run", pair.RUNS)
def test_relative_l2_gradients_average_once_across_four_ranks(run, monkeypatch):
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", e5)
    for module in (e5_probe, training, e5_run):
        monkeypatch.setattr(module, "rollout_loss", model.rollout_loss)
    pair.bind()
    with pytest.raises(ValueError):
        pair.bind()
    assert e5_probe.rollout_loss is training.rollout_loss is e5_run.rollout_loss
    assert e5_probe.e5 is e5_run.e5 is pair
    assert list(e5_run.artifacts(run)) == list(e5_run.artifacts(pair.B4))
    assert len(set(e5_run.artifacts(run))) == 958
    n = pair.schedule(run).batch
    batch = startup.draw_batch(np.random.default_rng(17), [60] * 220, n)
    torch.manual_seed(17)
    x = torch.randn(n, 4, 9, 2, 3, 5, requires_grad=True)
    y = torch.randn_like(x[:, :1])
    t = y[:, 0].flatten(2)
    expected = ((x[:, -1].flatten(2) - t).norm(dim=2) / (t.norm(dim=2) + 1e-6)).mean()
    parts = []
    for rank in range(4):
        sl = pair.rank_slice(run, rank)
        assert sl == slice(rank * (n // 4), (rank + 1) * (n // 4))
        assert e5_probe.partition(batch, 4, rank, n) == (batch[0][sl], batch[1][sl])
        parts.append(e5_run.rollout_loss(lambda h, g, c: h[:, -1], x[sl], None, None, y[sl]))
    ddp = torch.stack(parts).mean()
    torch.testing.assert_close(ddp, expected)
    torch.testing.assert_close(torch.autograd.grad(ddp, x)[0], torch.autograd.grad(expected, x)[0])
    for rank in (-1, 4, True):
        with pytest.raises(ValueError):
            pair.rank_slice(run, rank)
    with pytest.raises(ValueError):
        e5_probe.partition(batch, 4, 1, 12 - n)
