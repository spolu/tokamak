import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_fit import panels  # noqa: F401

from forecast.data import origins
from forecast.exports import digest
from forecast.fit import artifacts, train
from forecast.h4 import PARENT_REVISION, SCALE_PIN, initialize, schedule
from forecast.h4_scan import choose
from forecast.model import AxialT
from forecast.training import contract


def test_scan_and_schedule():
    scan = {
        "memory": 100,
        "results": [
            {"batch": b, "peak": p, "origins_s": s}
            for b, p, s in [(1, 30, 7), (2, 40, 9), (4, 55, 10), (8, 76, 11)]
        ],
    }
    assert choose([scan, scan]) == 8
    slow = {"memory": 80, "results": scan["results"][:-1] + [{"batch": 8, "oom": True}]}
    assert choose([scan, slow]) == 4
    for b in (1, 2, 4, 8):
        plan = schedule(b)
        assert plan.batch * plan.updates == 25000 and plan.horizon == 4
        assert plan.batch * plan.select_at[-1] == 25000
        assert plan.sample_seed == schedule(b, "digest").sample_seed


def test_four_step_windows_and_free_feedback(panels):  # noqa: F811
    training, valid = panels
    histories, _, _, targets = training.sample(np.random.default_rng(42), 8, horizon=4)
    assert targets.shape == (8, 4, 9, 2, 2, 2)
    for x, y in zip(histories, targets, strict=True):
        t = torch.where(training.frames[:, 0, 0, 0, 0] == x[-1, 0, 0, 0, 0])[0].item()
        assert any(t in a for a in training.four)
        torch.testing.assert_close(y, training.frames[t + 1 : t + 5])
    with pytest.raises(ValueError):
        valid.sample(np.random.default_rng(), 8, horizon=4)

    class Increment(torch.nn.Module):
        def forward(self, h, g, c):
            return h[:, -1] + 1

    score = valid.four_scores(Increment(), full=True, bf16=False)
    expected = []
    for r in valid.runs:
        t = origins(r.frame, 4)
        x = valid.scales.fields.apply(r.fields, 1)
        expected.append([np.mean((x[t] + i - x[t + i]) ** 2) for i in range(1, 5)])
    np.testing.assert_allclose(score["lead_mse"], np.mean(expected, 0), rtol=2e-6)
    assert score["origins"] == sum(map(len, valid.four))


def test_parent_and_paired_artifacts(panels, tmp_path):  # noqa: F811
    training, valid = panels

    def tiny():
        return AxialT(grid=(2, 2, 2), width=12, heads=3, depth=1)

    model = tiny()
    settings = {
        "horizon": 1,
        "scales": SCALE_PIN,
        "validation_markers": [r.marker_sha256 for r in valid.runs],
    }
    identity = contract(model, training.scales, revision=PARENT_REVISION, settings=settings)
    path = tmp_path / "source.pt"
    torch.save({"identity": identity, "step": 25000, "model": model.state_dict()}, path)
    other = tiny()
    with pytest.raises(ValueError, match="Unverified"):
        initialize(other, training.scales, valid.runs, path, "bad")
    with pytest.raises(ValueError, match="Wrong H=1"):
        initialize(other, training.scales, valid.runs[:-1], path, digest(path))
    initialize(other, training.scales, valid.runs, path, digest(path))
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    plan = replace(
        schedule(2, digest(path)), updates=2, warmup=1, log_every=1, recover_every=1, select_at=(2,)
    )
    dest = tmp_path / "run"
    seen = []
    train(
        other,
        training,
        valid,
        {},
        dest,
        "test",
        lambda f: seen.append(str(f.relative_to(dest))),
        lambda: None,
        plan=plan,
        bf16=False,
    )
    assert set(seen) == set(artifacts(plan))
    with (dest / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[-1]["scope"] == "full" and rows[-1]["train_h4_loss"] == ""
    assert all(float(r["valid_h4_loss"]) > 0 for r in rows)
    assert all(float(r["train_h4_loss"]) > 0 for r in rows[:-1])
    v = json.loads((dest / "scores/00002.json").read_bytes())["rollout"]["valid"]
    assert v["origins"] == sum(map(len, valid.four))
    assert np.mean(v["lead_mse"]) == pytest.approx(v["mse"])
