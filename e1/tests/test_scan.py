from dataclasses import replace

import numpy as np
import pytest
import torch
from test_fit import synthetic

from forecast.data import origins
from forecast.fit import artifacts
from forecast.matched import schedule
from forecast.model import AxialT, rollout_loss
from forecast.panels import Panel
from forecast.scan import FRAMES, FULL, VALUES, Setting
from forecast.stats import fit
from forecast.training import contract


def test_scan_budgets():
    assert Setting("batch", 4).schedule() == schedule(1)
    for axis in ("context", "batch"):
        for value in VALUES:
            case = Setting(axis, value)
            plan = case.schedule()
            assert plan.horizon == 1 and plan.batch * plan.updates == FRAMES == 200_000
            assert plan.batch * plan.warmup == 4000
            assert plan.batch * plan.recover_every == 4000
            assert tuple(plan.batch * x for x in plan.select_at) == FULL
            assert plan.multiplier(plan.updates - 1) == pytest.approx(0.1)
            assert plan.seed == 17 and plan.initialization == "scratch"
            assert len(set(artifacts(plan))) == 359
            assert case.counts[4] == ((26006, 12096) if axis == "context" else (26774, 12480))
    with pytest.raises(ValueError):
        Setting("context", 12)


@pytest.fixture
def runs():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    result = []
    for i, r in enumerate(synthetic("train32")):
        t = np.arange(82 + i % 3)
        t[40:] += 3
        x = rng.normal(size=(len(t), 9, 2, 2, 2)).astype("f4")
        result.append(replace(r, fields=x, frame=t, time_s=t * 2e-6, revision=t >= 36))
    return result, fit(result, "train32")


def test_context_scan_pairs_origins_and_targets_across_gaps(runs):
    data, scales = runs
    t = data[0].frame
    assert np.array_equal(origins(t, 4, history=32), np.r_[31:36, 71:78])
    with pytest.raises(ValueError):
        Panel(data, "train32", scales, "cpu", history=32, support_history=8)
    ref = Panel(
        data, "train32", scales, "cpu", monitor=4, history=32, support_history=32, sample_group=4
    )
    reference = ref.sample(np.random.default_rng(17), 4)
    for n in VALUES:
        p = Panel(
            data, "train32", scales, "cpu", monitor=4, history=n, support_history=32, sample_group=4
        )
        torch.manual_seed(17)
        m = AxialT(grid=(2, 2, 2), width=12, depth=1, heads=3, history=n)
        batch = p.sample(np.random.default_rng(17), 4)
        torch.testing.assert_close(batch[0], reference[0][:, -n:])
        torch.testing.assert_close(batch[1:], reference[1:])
        assert all(np.array_equal(a, b) for a, b in zip(p.four, ref.four, strict=True))
        assert contract(m, scales, revision="test", settings={})["history"] == n
        assert m.blocks[0].time.cos.shape[0] == n
        loss = rollout_loss(m, *batch)
        loss.backward()
        assert all(torch.isfinite(q.grad).all() for q in m.parameters())
        assert len(p.four_scores(m, full=False, bf16=False)["lead_mse"]) == 4
        assert p.measure(m, full=True, bf16=False)["targets"] == sum(map(len, ref.eligible))
        with pytest.raises(ValueError):
            m(batch[0][:, 1:], *batch[1:3])


def test_batch_scan_preserves_original_batch4_draw_order(runs):
    data, scales = runs
    original = Panel(data, "train32", scales, "cpu")
    scan = Panel(data, "train32", scales, "cpu", sample_group=4)
    rng = np.random.default_rng(17)
    ref = [original.sample(rng, 4) for _ in range(16)]
    expected = tuple(torch.cat(q) for q in zip(*ref, strict=True))
    for batch in VALUES:
        sampler = np.random.default_rng(17)
        draws = [scan.sample(sampler, batch) for _ in range(64 // batch)]
        actual = tuple(torch.cat(q) for q in zip(*draws, strict=True))
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        assert sampler.bit_generator.state == rng.bit_generator.state
    with pytest.raises(ValueError):
        scan.sample(rng, 6)
