"""Exercise interrupted M-1 fitting without cloud, private data or a GPU."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tokop.cli.budget import Budget
from tokop.data.manufactured import STATS, fixture


@pytest.fixture
def fit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import m_fit

    return m_fit


def test_stopping_and_earliest_tie(fit):
    cfg = {"epochs": 5, "patience": 2}
    curve = [{"epoch": i + 1, "selection_nrmse": val} for i, val in enumerate([2, 1, 1, 1, 0.5])]
    assert fit.selected(curve[:4], cfg) == 2
    with pytest.raises(ValueError, match="continued"):
        fit.selected(curve, cfg)


def test_train_restart_and_evaluate(fit, tmp_path, monkeypatch):
    p = fit.p
    w = fixture(6)
    w.actuator_t = w.actuator_t.copy()
    stats = {"sensor_mean": np.zeros(115), "sensor_std": np.ones(115), "sensor_use": np.ones(115, bool)}
    inputs = p.b.prepare(
        w, np.repeat(w.profile_x[:, None], 10, axis=1), np.ones((6, 10, 115)), STATS, stats, "cpu"
    )
    field = torch.randn(2, 65, 65)
    geometry = torch.randn(2, 3)
    contour = torch.zeros(2, 32, 2)
    for x in field, geometry, contour:
        x[0] = torch.nan
    ds = p.b.Dataset(
        inputs, torch.randn(6, 10, 120, 2), torch.arange(60).view(6, 10) % 2, field, geometry, contour
    )
    obj = p.b.Objective(
        torch.randn(256, 4225) / 65, torch.zeros(259), torch.ones(259), torch.ones(3), torch.ones(2)
    )
    names = ("train", "selection", "report", "isolated", "sustained")
    data = dict.fromkeys(names, ds)
    windows = dict.fromkeys(names, w)
    audit = {"stats": STATS, "evaluator_std": [300.0, 1e19]}
    cfg = {"training": {"epochs": 2, "microbatch": 3, "patience": 8}, "name": "A-P", "seed": 17}
    budget = Budget(tmp_path / "budget.json")
    args = (cfg, audit, windows, data, obj, budget, "cpu")
    first = tmp_path / "interrupted"
    other = tmp_path / "matched"
    save = fit.atomic_json

    def interrupt(path, value):
        if path.name == "curve.json":
            raise InterruptedError
        save(path, value)

    with monkeypatch.context() as mx:
        mx.setattr(fit, "atomic_json", interrupt)
        with pytest.raises(InterruptedError):
            fit.training(first, *args)
    assert (first / "latest.pt").is_file() and not (first / "curve.json").exists()
    assert fit.training(first, *args) == fit.training(other, *args)

    def values(path):
        return [r["selection_nrmse"] for r in json.loads((path / "curve.json").read_text())]

    np.testing.assert_array_equal(values(first), values(other))
    result = fit.evaluate(first, cfg, audit, windows, data, budget, "cpu")
    assert result["layout"] == [["report", 6], ["isolated", 6], ["sustained", 6]]
    assert result["prediction_sha256"] == fit.verified(first, cfg)["prediction_sha256"]
    assert np.load(first / "pred.npy").shape == (18, 10, 120, 2)
    aux = torch.load(first / "panel.pt", weights_only=True)
    assert aux["field_codes"].shape == (6, 10, 259)
    assert aux["sensors"].numel() == int(aux["sensor_mask"].sum())
    assert aux["profiles"].numel() == int((aux["profile_mask"] & inputs.profiles.isfinite()).sum())
    with (first / "panel.pt").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        fit.verified(first, cfg)
