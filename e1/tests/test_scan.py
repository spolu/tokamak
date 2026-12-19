import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_fit import synthetic

from forecast.data import FIELDS, origins
from forecast.exports import PIN
from forecast.fit import artifacts
from forecast.matched import schedule
from forecast.model import AxialT, rollout_loss
from forecast.panels import SCALE_PIN, Panel
from forecast.scan import CONTEXTS, FRAMES, FULL, VALUES, Setting
from forecast.stats import fit
from forecast.training import contract


def test_frozen_reference_matches_scan_and_scorecard():
    folder = Path(__file__).resolve().parents[2] / "results/E1"
    ref = json.loads((folder / "reference.json").read_bytes())
    setting = Setting("context", 4)
    assert ref["history"] == setting.history == 4
    assert ref["support_history"] == setting.support_history == 32
    assert ref["sample_group"] == setting.batch == 4
    assert ref["schedule"] == json.loads(json.dumps(asdict(setting.schedule())))
    assert ref["split_sha256"] == PIN and ref["scales_sha256"] == SCALE_PIN
    with torch.device("meta"):
        model = AxialT(history=setting.history)
    assert sum(p.numel() for p in model.parameters()) == ref["model"]["parameters"]
    with (folder / "context-scan.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["value"] == "4" and r["scope"] == "full"]
    best = min(rows, key=lambda r: (float(r["valid_loss"]), int(r["step"])))
    assert int(best["step"]) == ref["checkpoint"]["step"] == 50000
    assert int(best["valid_reset_windows"]) == ref["origins"]["validation_reset"] == 12144
    assert int(best["valid_four_windows"]) == ref["origins"]["validation_four"] == 12096
    v = ref["validation"]
    assert tuple(row["name"] for row in v["fields"]) == FIELDS
    for key in ("reset_mse", "persistence_mse"):
        assert np.mean([r[key] for r in v["fields"]]) == pytest.approx(v[key])
    assert float(best["valid_loss"]) == v["reset_mse"]
    assert float(best["valid_h4_loss"]) == v["four_step_mean_mse"]
    assert [float(best[f"valid_lead_{i}"]) for i in range(1, 5)] == v["four_step_lead_mse"]


def test_scan_budgets():
    assert Setting("batch", 4).schedule() == schedule(1)
    for axis, values in (("context", CONTEXTS), ("batch", VALUES)):
        for value in values:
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
    for size in (1, 2, 3):
        with pytest.raises(ValueError):
            Setting("batch", size)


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
    for n in CONTEXTS:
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


@pytest.mark.parametrize("history", [1, 2, 3])
def test_short_context_rollout_has_no_historical_padding_or_teacher_forcing(runs, history):
    data, scales = runs
    p = Panel(data, "train32", scales, "cpu", monitor=2, history=history, support_history=32)
    calls = []

    class Latest(torch.nn.Module):
        def forward(self, history, geometry, controls):
            calls.append(history.clone())
            return history[:, -1] + 1

    p.four_scores(Latest(), full=False, bf16=False)
    assert len(calls) == 4 * len(data)
    for j in range(0, len(calls), 4):
        assert calls[j].shape[1] == history
        for k in range(j + 1, j + 4):
            prev = calls[k - 1]
            torch.testing.assert_close(calls[k], torch.cat((prev[:, 1:], prev[:, -1:] + 1), 1))


def test_single_frame_temporal_attention_has_no_choice():
    torch.manual_seed(17)
    m = AxialT(grid=(2, 2, 2), width=12, depth=1, heads=3, history=1)
    layer = m.blocks[0].time
    x = torch.randn(2, 1, 1, 1, 1, 12)
    out = layer(x, 1)
    # With one key, softmax is exactly one: the temporal block still projects V.
    torch.testing.assert_close(out, layer.out(layer.qkv(x)[..., 24:]))
    out.sum().backward()
    q, k, v = layer.qkv.weight.grad.chunk(3)
    assert not q.any() and not k.any() and v.any()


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
