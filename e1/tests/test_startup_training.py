"""The default forecast dataset includes startup without changing a single score origin."""

import csv
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_fit import synthetic

from forecast import fit, panels, relative, startup
from forecast.model import AxialT, rollout_loss
from forecast.stats import fit as fit_scales
from forecast.training import update as mse_update
from nullstart import fit as e4b
from nullstart import replay


def runs(name):
    result = []
    for i, run in enumerate(synthetic(name)):
        frame = np.arange(53 + i % 4)
        fields = np.resize(run.fields, (len(frame), *run.fields.shape[1:]))
        result.append(
            replace(run, frame=frame, time_s=frame * 2e-6, revision=frame >= 17, fields=fields)
        )
    return result


def test_scale_up_update_rejects_nonfinite_and_nonstandard_batches():
    model = AxialT(grid=(2, 2, 2), width=12, depth=1, heads=3, history=4)
    opt = torch.optim.AdamW(model.parameters())
    history = torch.ones(4, 4, 9, 2, 2, 2)
    inputs = (history, torch.zeros(4, 11, 2, 2, 2), torch.ones(4, 3))
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError):
        relative.update(model, opt, (*inputs, history[:, :2]))
    with pytest.raises(ValueError):
        relative.update(model, opt, (*inputs, history[:, :1]), recompute=True)
    with pytest.raises(FloatingPointError, match="loss"):
        relative.update(model, opt, (*inputs, torch.full_like(history[:, :1], float("nan"))))
    assert not opt.state
    assert all(torch.equal(p, q) for p, q in zip(before, model.parameters(), strict=True))


def test_prepare_and_fit_include_startup_only_in_optimizer(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    train, valid = runs("train32"), runs("validation")
    scales = fit_scales(train, "train32")
    control = panels.Panel(
        train, "train32", scales, "cpu", history=4, support_history=32, sample_group=4
    )
    validation = panels.Panel(valid, "validation", scales, "cpu", history=4, support_history=32)

    def load(root, device, **kwargs):
        assert kwargs == {"history": 4, "support_history": 32, "sample_group": 4}
        return control, validation, {"native": True}

    monkeypatch.setattr(panels, "prepare", load)
    training, scoring, baseline = startup.prepare(tmp_path, "cpu", lambda: None)
    assert training.scales is scoring.scales is scales
    assert scoring is validation and training.base is control
    assert baseline["native_8"] == {"native": True}
    for p in (training, scoring):
        expected = sum(len(r.frame) - 32 for r in (train if p is training else valid))
        assert baseline[p.name]["targets"] == sum(map(len, p.support(1))) == expected
        assert sum(map(len, p.support(4))) == expected - 3 * len(p.probes)
    assert training.policy["training_targets"] == baseline["train32"]["targets"] + 31 * len(train)
    with pytest.raises(ValueError):
        startup.StartupTraining(validation)
    with pytest.raises(ValueError, match="objective"):
        startup.StartupTraining(control, objective="unknown")
    with pytest.raises(ValueError):
        scoring.sample(np.random.default_rng(), 4)

    n = len(train[-1].frame)
    hist, _, _, truth = training.batch([31] * 4, [1, 17, 31, n - 1])
    frames = torch.from_numpy(scales.fields.apply(train[-1].fields, 1))
    torch.testing.assert_close(hist[0], replay.initial(frames[0]))
    for j, t in enumerate((1, 17, 31, n - 1)):
        torch.testing.assert_close(truth[j, 0], frames[t])
        if t >= 4:
            torch.testing.assert_close(hist[j], frames[t - 4 : t])

    # The census must follow this plan, not the E4b schedule or the initialization seed.
    plan = fit.Schedule(
        updates=2, warmup=1, log_every=1, recover_every=2, select_at=(2,), sample_seed=29
    )
    model = AxialT(grid=(2, 2, 2), width=12, depth=1, heads=3, history=4)
    # Check the first real optimizer batch independently of the shared loss function.
    batch = training.sample(np.random.default_rng(plan.sample_seed), plan.batch)
    with torch.no_grad():
        pred = model(*batch[:3])
        y = batch[3][:, 0].flatten(2)
        error = pred.flatten(2) - y
        relative = (error.norm(dim=2) / (y.norm(dim=2) + 1e-6)).mean().item()
        mse = error.square().mean().item()
        assert relative != pytest.approx(mse)
        assert startup.optimizer_step(e4b.NullTraining(control)) is mse_update
        assert startup.optimizer_step(control) is mse_update
        assert rollout_loss(model, *batch).item() == pytest.approx(mse)
    out = tmp_path / "fit"
    result = fit.train(
        model,
        training,
        scoring,
        baseline,
        out,
        "fixture",
        lambda path: None,
        lambda: None,
        plan=plan,
        track_four=True,
        bf16=False,
    )
    state = torch.load(out / result["checkpoint"], map_location="cpu", weights_only=True)
    assert state["identity"]["settings"]["objective"] == "relative"
    with (out / "updates.csv").open() as f:
        assert float(next(csv.DictReader(f))["batch_train_loss"]) == pytest.approx(relative)
    assert result["selected"]["valid_loss"] == scoring.measure(model, full=True, bf16=False)["mse"]
    policy = state["identity"]["settings"]["startup"]
    assert policy == training.policy and "experiment" not in policy
    assert policy["first_target"] == 1 and policy["padding"] == "zero_after_standardization"
    census = json.loads((out / "baseline.json").read_bytes())["startup"]
    rng = np.random.default_rng(plan.sample_seed)
    stream = hashlib.sha256()
    for _ in range(plan.updates):
        ids = rng.integers(len(train), size=4)
        targets = [rng.integers(1, len(train[i].frame)) for i in ids]
        stream.update(np.array([ids, targets], dtype="<i8").tobytes())
    assert stream.hexdigest() == census["draw_sha256"]
    assert state["sampler"] == rng.bit_generator.state
    digest = hashlib.sha256(json.dumps(state["sampler"], sort_keys=True).encode()).hexdigest()
    assert census["sampler"] == {"2": digest}


@pytest.mark.parametrize("bad", [[1, 2, 3, 4, 5], [0, 1, 1, 2, 3], [0, 1, 3, 4, 5]])
def test_invalid_clocks_never_become_padding(bad):
    with pytest.raises(ValueError, match="startup"):
        startup.lengths([bad])
