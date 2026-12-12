from argparse import Namespace

import numpy as np
import pytest
import torch

from tokop.cli.pilot import forecast
from tokop.data.manufactured import STATS, fixture
from tokop.data.source import CacheBudget
from tokop.data.windows import ForecastInputs
from tokop.run import build_model, inputs, predict


def test_forecast_does_not_require_targets(tmp_path):
    w = fixture(2)
    batch = ForecastInputs.from_mapping(vars(w))
    model = build_model("attention")
    cfg = {"batch_size": 2, "protocol": "command_only", "zero_actuators": False}
    args = Namespace(
        inputs=tmp_path / "context.npz",
        checkpoint=tmp_path / "demo.pt",
        device="cpu",
        output=tmp_path / "forecast.npz",
    )
    np.savez(args.inputs, **vars(batch))
    torch.save(
        {"weights": model.state_dict(), "model": "attention", "config": cfg, "stats": STATS},
        args.checkpoint,
    )
    forecast(args)
    expected = predict(model, inputs(w, STATS, cfg), STATS, 2, "cpu")
    with np.load(args.output) as result:
        np.testing.assert_array_equal(result["prediction"], expected)
    batch.profile_t = batch.profile_t + 1
    with pytest.raises(ValueError, match="profile time"):
        batch.validate()


def test_cache_hard_cap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    budget = CacheBudget(1e-6)
    budget.reserve(999)
    with pytest.raises(RuntimeError, match="budget"):
        budget.reserve(2)
    with pytest.raises(ValueError):
        CacheBudget(51)
