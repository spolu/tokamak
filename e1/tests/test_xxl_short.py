"""The follow-up changes the schedule and rank layout, never the historical E5 panel."""

from dataclasses import asdict

import pytest
import torch

import xxl_short as short
from forecast import e5, e5_probe, e5_run


def test_matched_schedule_and_slices():
    run = short.RUN
    plan = short.schedule(run)
    base = e5.schedule("xxl-1.6m")
    assert short.RUNS == {"xxl-1m": ("xxl", 1_000_000)}
    assert plan.updates * plan.batch == 1_000_000
    assert plan.warmup == 5000 and plan.multiplier(4999) == 1.0
    assert plan.multiplier(249999) == pytest.approx(0.1)
    assert plan.select_at == (50000, 100000, 150000, 200000, 250000)
    assert all(
        v == asdict(base)[k]
        for k, v in asdict(plan).items()
        if k not in ("updates", "warmup", "select_at")
    )
    assert [list(range(4))[short.rank_slice(run, r)] for r in short.DEVICES[run]] == [
        [0, 1],
        [2, 3],
    ]
    with pytest.raises(ValueError):
        short.rank_slice(run, 2)
    with torch.device("meta"):
        assert sum(p.numel() for p in short.build("xxl").parameters()) == 95_958_088


def test_dedicated_driver(monkeypatch):
    for module in (e5_run, e5_probe):
        monkeypatch.setattr(module, "e5", e5)
    short.bind()
    assert e5_run.e5 is e5_probe.e5 is short
    assert short.RUN not in e5.RUNS and len(e5.RUNS) == 3
    keys = list(e5_run.artifacts(short.RUN))
    assert len(set(keys)) == len(keys) == 625
    assert "recover/250000.pt" in keys and "scores/250000.json" in keys
    assert len(list(e5_run.artifacts(short.RUN, 200000))) == 514
    with pytest.raises(ValueError):
        list(e5_run.artifacts("xxl-1.6m"))
