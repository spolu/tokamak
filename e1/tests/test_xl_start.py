"""XL startup × context: sampler alignment, checkpoint RNG, physical DDP and deployment inputs."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import xl_batch
import xl_start as xs
from forecast import e5, e5_inputs, e5_probe, e5_run, model, relative, startup, training
from forecast.exports import cohort
from freerun import e5_replay
from nullstart import replay


def test_factorial_schedule_and_identical_parameters():
    assert tuple(xs.DEVICES.values()) == ((0, 1), (2, 3), (4, 5), (6, 7))
    for run, (size, count) in xs.RUNS.items():
        plan = xs.schedule(run)
        assert plan.batch == 8 and plan.updates * plan.batch == count == 3_200_000
        assert plan.peak_lr == xl_batch.schedule(xl_batch.B8).peak_lr
        assert plan.warmup == 8000 and plan.select_at[-1] == 400_000
        assert plan.startup_mix == run.endswith("-boost")
        assert plan.history == xs.CONTEXTS[size]
        assert [xs.rank_slice(run, i) for i in (0, 1)] == [slice(0, 4), slice(4, 8)]
        with pytest.raises(ValueError):
            xs.rank_slice(run, 2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        ref = e5.build("xl")
        for size, h in xs.CONTEXTS.items():
            torch.manual_seed(17)
            net = xs.build(size)
            assert net.history == h and sum(p.numel() for p in net.parameters()) == 28_049_704
            assert all(
                torch.equal(p, q) for p, q in zip(net.parameters(), ref.parameters(), strict=True)
            )
            assert all(b.time.cos.shape[0] == h for b in net.blocks)


def test_mixture_exact_over_all_tickets_and_no_reweighting_runs():
    draws = iter(np.arange(2000).reshape(-1, 8))
    extra = SimpleNamespace(integers=lambda n, size: next(draws))
    primary = np.random.default_rng(17)
    check = np.random.default_rng(17)
    sizes = [550 + i for i in range(220)]
    changes = []
    for _ in range(250):
        a, b = startup.draw_batch(check, sizes, 8)
        ids, targets = startup.draw_batch(primary, sizes, 8, extra=extra)
        assert a == ids and all(0 < t < sizes[i] for i, t in zip(ids, targets, strict=True))
        changes.extend(zip(b, targets, strict=True))
    assert all(t == v for t, v in changes[:1700])
    np.testing.assert_array_equal(
        np.bincount([v for _, v in changes[1700:]])[1:], [7] * 20 + [2] * 80
    )
    assert primary.bit_generator.state == check.bit_generator.state


@pytest.mark.parametrize("boost", [False, True])
def test_paired_10000_step_production_recovery_and_next_update(boost, monkeypatch):
    sizes = [550 + i for i in range(220)]
    name = "boost" if boost else "base"
    plans = [
        replace(xs.schedule(f"xl-c{h}-{name}"), updates=10000, select_at=(10000,)) for h in (4, 8)
    ]
    a, b = [e5_inputs.serial(sizes, p)["10000"] for p in plans]
    for key in ("interval", "draw_sha256", "sampler", "age_bands", "per_run"):
        assert a[key] == b[key]
    assert a["padded_by_target"] == b["padded_by_target"][:3] and len(b["padded_by_target"]) == 7
    assert b["g0_visible"] > a["g0_visible"] == sum(b["padded_by_target"][:4])
    assert sum(a["age_bands"]) == 80000
    rng, extra = startup.streams(plans[1])
    draws = torch.tensor([startup.draw_batch(rng, sizes, 8, extra=extra) for _ in range(10000)])
    ranks = draws.chunk(2, dim=-1)

    def gather(out, local):
        torch.testing.assert_close(local, ranks[0])
        out[:] = ranks

    monkeypatch.setattr(e5_probe.dist, "all_gather", gather)
    e5_run.verify_draws(ranks[0].tolist(), "cpu", 2, plans[1], rng, b, extra=extra)
    state = copy.deepcopy(startup.sampler_state(rng, extra))
    expected = startup.draw_batch(rng, sizes, 8, extra=extra)
    r, e = startup.streams(plans[1])
    startup.restore_sampler(r, e, state)
    assert startup.draw_batch(r, sizes, 8, extra=e) == expected
    if boost:
        with pytest.raises(ValueError, match="Sampler divergence"):
            e5_run.verify_draws(ranks[0].tolist(), "cpu", 2, plans[1], r, b, extra=e)


def test_all_eight_initial_histories_and_four_lead_targets(monkeypatch):
    host = object.__new__(e5_probe.Host)
    host.sizes = [15, 19]
    host.device = torch.device("cpu")
    host.history = 8
    host.geo = host.ctrl = torch.tensor([17, 23])
    host.frames = (
        torch.arange(1, 35, dtype=torch.float32).view(-1, 1, 1, 1, 1).expand(34, 9, 1, 1, 1)
    )
    monkeypatch.setattr(e5_probe.data, "GRID", (1, 1, 1))
    host.buffers = {n: torch.empty(n, 9, 1, 1, 1) for n in (9, 12)}
    e5_probe.check_startup(host, 0, 1, lambda: None)
    h, _, _, y = host.batch([1], [2], 4)
    assert h[0, :, 0, 0, 0, 0].tolist() == [0] * 6 + [16, 17]
    assert y[0, :, 0, 0, 0, 0].tolist() == [18, 19, 20, 21]
    assert host.frames[14, 0, 0, 0, 0] == 15


def test_gradient_two_ranks_and_one_objective(monkeypatch):
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", e5)
    for module in (e5_probe, e5_run, training):
        monkeypatch.setattr(module, "rollout_loss", model.rollout_loss)
    xs.bind()
    assert (
        e5_run.rollout_loss is training.rollout_loss is e5_probe.rollout_loss is relative.one_step
    )
    for run in xs.RUNS:
        assert len(set(e5_run.artifacts(run))) == 958
        h = xs.schedule(run).history
        x = torch.randn(8, h, 9, 2, 2, 2, requires_grad=True)
        y = torch.randn_like(x[:, :1])
        losses = []
        for rank in (0, 1):
            sl = xs.rank_slice(run, rank)
            losses.append(e5_run.rollout_loss(lambda v, g, c: v[:, -1], x[sl], None, None, y[sl]))
        ddp = torch.stack(losses).mean()
        ref = relative.relative_l2(x[:, -1], y[:, 0])
        torch.testing.assert_close(ddp, ref)
        torch.testing.assert_close(torch.autograd.grad(ddp, x)[0], torch.autograd.grad(ref, x)[0])


def test_c8_warm_and_cold_never_see_targets_including_across_frame_1000(monkeypatch):
    class Recorder(torch.nn.Module):
        history = 8
        endpoint = ("xl-c8-base", "pin")

        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.seen = []

        def forward(self, h, g, c):
            self.seen.append(h.flatten().tolist())
            return h[:, -1] + 0.01

    net = Recorder().eval()
    first = torch.tensor([[[[2.0]]]])
    pred, problem = replay.evolve(
        net, replay.initial(first, 8), torch.zeros(1), torch.ones(1), 1003, lambda: None
    )
    assert not problem and len(pred) == 1003
    assert net.seen[0] == [0] * 7 + [2] and net.seen[7][0] == 2 and net.seen[8][0] > 2
    np.testing.assert_array_equal(net.seen[1000], pred[992:1000].ravel())
    net.seen.clear()
    case = cohort("validation")[0]
    n = 600
    run = SimpleNamespace(
        case=case,
        marker_sha256="marker",
        frame=np.arange(n),
        time_s=np.arange(n) * 2e-6,
        revision=np.zeros(n),
        geometry=np.ones(1, dtype="f4"),
        controls=np.ones(1, dtype="f4"),
        fields=(np.arange(n, dtype="f4") / 100).reshape(n, 1, 1, 1, 1),
    )
    transform = SimpleNamespace(apply=lambda x, axis: x)
    panel = SimpleNamespace(
        validation=["marker"],
        scales=SimpleNamespace(fields=transform, geometry=transform, controls=transform),
    )
    monkeypatch.setattr(e5_replay.inputs, "origin", lambda *args: 499)
    run.fields[500:] = 999
    record = e5_replay.warm(net, run, panel, lambda: None)
    assert record["origin"] == 499 and record["frame"].tolist() == list(range(500, 600))
    np.testing.assert_array_equal(net.seen[0], run.fields[492:500].ravel())
    assert np.max(net.seen) < 7
