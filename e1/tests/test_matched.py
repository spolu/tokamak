import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_fit import panels  # noqa: F401

from forecast.fit import artifacts, train
from forecast.matched import schedule
from forecast.model import AxialT
from forecast.panels import Panel


def test_equal_compute_contract():
    for h in (4, 8):
        plan = schedule(h)
        assert plan.batch * plan.horizon == 32
        assert plan.updates * plan.batch * h == 200_000
        assert plan.updates == 6250 and plan.warmup == 250
        assert plan.select_at == (1250, 3125, 6250)
        assert plan.initialization == "scratch" and plan.parent_sha256 is None
        assert len(set(artifacts(plan))) == 359
        assert plan.multiplier(249) == 1
        assert plan.multiplier(6249) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        schedule(16)


def test_direct_h1_schedule():
    plan = schedule(1)
    assert (plan.horizon, plan.batch, plan.updates) == (1, 4, 50_000)
    assert plan.seed == 17 and plan.sample_seed is None and plan.parent_sha256 is None
    assert plan.eight_every is None
    assert plan.multiplier(999) == 1 and plan.multiplier(49_999) == pytest.approx(0.1)
    assert plan.recover_every * plan.batch == 4_000
    assert tuple(i * plan.batch for i in plan.select_at) == (40_000, 100_000, 200_000)
    assert len(set(artifacts(plan))) == 359


def test_four_step_scoring_does_not_change_h1_training(tmp_path, panels):  # noqa: F811
    plan = replace(schedule(1), updates=3, warmup=1, log_every=1, recover_every=1, select_at=(3,))
    for track in (False, True):
        torch.manual_seed(17)
        model = AxialT(grid=(2, 2, 2), width=12, heads=3, depth=1)
        dest = tmp_path / str(track)
        train(
            model,
            *panels,
            {},
            dest,
            "test",
            lambda _: None,
            lambda: None,
            plan=plan,
            bf16=False,
            track_four=track,
        )
    a, b = [
        torch.load(tmp_path / name / "recover/00003.pt", weights_only=True)
        for name in ("False", "True")
    ]
    assert a["sampler"] == b["sampler"]
    assert b["identity"]["settings"]["track_four"]
    torch.testing.assert_close(a["model"], b["model"], rtol=0, atol=0)
    torch.testing.assert_close(a["optimizer"], b["optimizer"], rtol=0, atol=0)
    with (dest / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 and all(r["valid_h4_loss"] and r["valid_lead_4"] for r in rows)
    assert all(r["train_h4_loss"] for r in rows[:-1]) and not rows[-1]["train_h4_loss"]
    assert "valid_h8_loss" not in rows[0]
    assert all(r["train_loss"] and r["valid_loss"] for r in rows)


def test_h8_support_and_feedback(panels):  # noqa: F811
    training, valid = panels
    hist, _, _, target = training.sample(np.random.default_rng(12), 4, horizon=8)
    assert target.shape == (4, 8, 9, 2, 2, 2)
    for x, y in zip(hist, target, strict=True):
        t = torch.where(training.frames[:, 0, 0, 0, 0] == x[-1, 0, 0, 0, 0])[0].item()
        assert any(t in a for a in training.support(8))
        torch.testing.assert_close(y, training.frames[t + 1 : t + 9])

    class Add(torch.nn.Module):
        def forward(self, h, g, c):
            return h[:, -1] + 1

    scores = valid.free_scores(Add(), 8, full=True, bf16=False)
    assert scores["origins"] == sum(map(len, valid.eight)) < sum(map(len, valid.four))
    expected = []
    for t in valid.eight:
        expected.append(
            [float(((valid.frames[t] + i - valid.frames[t + i]) ** 2).mean()) for i in range(1, 9)]
        )
    np.testing.assert_allclose(scores["lead_mse"], np.mean(expected, 0), rtol=1e-6)


@pytest.mark.parametrize("horizon", [4, 8])
def test_matched_schedule_logs(tmp_path, panels, horizon):  # noqa: F811
    trainset, valid = (Panel(p.runs, p.name, p.scales, "cpu", monitor=2) for p in panels)
    plan = replace(
        schedule(horizon),
        updates=4,
        warmup=1,
        batch=1,
        log_every=1,
        recover_every=1,
        select_at=(2, 4),
        eight_every=2,
    )
    dest = tmp_path / "job"
    model = AxialT(grid=(2, 2, 2), width=12, heads=3, depth=1)
    seen = set()
    train(
        model,
        trainset,
        valid,
        {},
        dest,
        "test",
        lambda f: seen.add(str(f.relative_to(dest))),
        lambda: None,
        plan=plan,
        bf16=False,
    )
    assert seen == set(artifacts(plan))
    with (dest / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7 and [r["step"] for r in rows if r["train_h8_loss"]] == ["0", "2", "4"]
    assert rows[-1]["valid_h8_lead_8"] and not rows[-1]["train_h8_loss"]
    assert all(r["valid_lead_4"] for r in rows)
    first = json.loads((dest / "scores/00002.json").read_bytes())
    assert "eight" not in first
    last = json.loads((dest / "scores/00004.json").read_bytes())
    assert last["eight"]["valid"]["origins"] == sum(map(len, valid.eight))
    assert last["rollout"]["valid"]["origins"] == sum(map(len, valid.four))
    assert last["eight"]["valid"]["lead_mse"][-1] == float(rows[-1]["valid_h8_lead_8"])
