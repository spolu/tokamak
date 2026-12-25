"""Loss arithmetic, global-batch partitioning and replay coverage. CPU only."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import norm_grid
import xxl_norms as norms
from forecast import e5, e5_probe, e5_run, exports, model, relative, training
from forecast.data import GRID


@pytest.mark.parametrize("name", norms.PAIR_RUNS)
def test_objective_and_two_rank_reduction(name):
    rng = np.random.default_rng(42)
    x, y = [rng.normal(size=(4, 9, 3, 5, 2)).astype("f4") for _ in range(2)]
    y *= np.arange(1, 10)[None, :, None, None, None]
    x[0] = y[0]
    x[2] *= 10
    xn, yn = torch.tensor(x, requires_grad=True), torch.tensor(y)
    losses = []
    for a, b in zip(x.reshape(-1, 30), y.reshape(-1, 30), strict=True):
        d = a.astype(float) - b
        losses.append(
            {
                "rmse": np.sqrt(np.mean(d**2) + 1e-12),
                "mae": np.mean(abs(d)),
                "relative": np.linalg.norm(d) / (np.linalg.norm(b.astype(float)) + 1e-6),
                "weighted": np.mean(d**2)
                / (np.sqrt(np.mean(b.astype(float) ** 2)) + 1e-6 / np.sqrt(d.size)),
            }[name]
        )
    full = norms.objective(name, xn, yn)
    assert float(full.detach()) == pytest.approx(np.mean(losses), rel=1e-6)
    parts = [norms.rank_slice(name, rank) for rank in range(2)]
    split = torch.stack([norms.objective(name, xn[s], yn[s]) for s in parts]).mean()
    torch.testing.assert_close(full, split)
    grad = torch.autograd.grad(full, xn)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(split, xn)[0])
    assert torch.isfinite(grad).all() and not grad[0].count_nonzero()
    zeros = torch.zeros_like(yn)
    assert torch.isfinite(norms.objective(name, xn.bfloat16(), zeros))


@pytest.mark.parametrize("name", norms.RUNS)
def test_probe_and_optimizer_use_same_objective(name, monkeypatch):
    for module in (e5_probe, e5_run, training):
        monkeypatch.setattr(module, "rollout_loss", model.rollout_loss)
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", e5)
    norms.bind(name)
    with pytest.raises(ValueError):
        norms.bind(name)
    assert e5_probe.rollout_loss is training.rollout_loss is e5_run.rollout_loss
    history = torch.ones(2, 4, 9, 1, 2, 3)
    y = torch.full_like(history[:, :1], 3)
    args = (lambda h, g, c: h[:, -1], history, None, None, y)
    assert e5_run.rollout_loss(*args) == pytest.approx(
        float(norms.objective(name, history[:, -1], y[:, 0]))
    )
    for change in (history, y[:, :0]):
        with pytest.raises(ValueError):
            e5_run.rollout_loss(*args[:-1], change)
    assert e5_run.e5.schedule(name) == e5.schedule("xxl-1.6m")
    assert set(e5_run.artifacts(name)) == set(norms.fit_artifacts(name))


@pytest.mark.parametrize("name", [*norms.PAIR_RUNS, None])
def test_standalone_pair(name, monkeypatch):
    for module in (e5_probe, e5_run, training):
        monkeypatch.setattr(module, "rollout_loss", model.rollout_loss)
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", e5)
    expected = list(norms.fit_artifacts(name or "relative"))
    if name is None:
        assert norms.pair().RUN == "relative"
        config = norms.bind_pair()
        name = "relative"
    else:
        config = norms.bind_pair(name)
    assert e5_run.e5 is e5_probe.e5 is config
    assert config.RUNS == {name: ("xxl", 1_600_000)}
    assert config.DEVICES == {name: (0, 1)}
    assert config.schedule(name) == e5.schedule("xxl-1.6m")
    assert config.STOP is e5.STOP
    assert config.rank_slice(name, 1) == slice(2, 4)
    assert e5_run.rollout_loss is e5_probe.rollout_loss is training.rollout_loss
    assert e5_run.rollout_loss.args == (name,)
    assert list(norms.fit_artifacts(name)) == list(e5_run.artifacts(name)) == expected
    assert len(expected) == 958
    with pytest.raises(ValueError):
        norms.bind_pair(name)


def test_relative_l2_stabilizes_each_target_norm_in_fp32():
    y = torch.zeros(2, 9, 1, 1, 4, dtype=torch.bfloat16)
    y[1] = 5e-7
    x = torch.ones_like(y)
    loss = relative.relative_l2(x, y)
    # Four equal cells: norm is twice the amplitude. Add epsilon after the norm.
    a = y[1, 0, 0, 0, 0].item()
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx((2 / 1e-6 + 2 * (1 - a) / (2 * a + 1e-6)) / 2)
    with pytest.raises(ValueError):
        relative.relative_l2(x[:, :1], y)


def test_weighted_is_quadratic_with_one_inverse_target_factor():
    y = torch.ones(2, 9, *GRID)
    y[0, 0] *= 4
    y[1, 0] = 0
    e = torch.ones_like(y)
    e[:, 1] *= 10
    x = (y + e).requires_grad_()
    loss = norms.objective("weighted", x, y)
    (g,) = torch.autograd.grad(loss, x)
    assert torch.isfinite(g).all() and g.dtype == torch.float32
    assert float(g[0, 0, 0, 0, 0] / g[0, 2, 0, 0, 0]) == pytest.approx(0.25)
    assert float(g[0, 1, 0, 0, 0] / g[0, 2, 0, 0, 0]) == pytest.approx(10)
    assert float(g[1, 0, 0, 0, 0]) == pytest.approx(2 / (18 * np.sqrt(np.prod(GRID)) * norms.EPS))
    torch.testing.assert_close(
        loss.detach(), norms.objective("weighted", x.bfloat16(), y.bfloat16())
    )
    assert norms.objective("weighted", y, y).item() == 0
    assert "weighted" not in norms.RUNS and "weighted" not in norms.DEVICES
    with pytest.raises(ValueError):
        norms.bind("weighted")


def test_output_gradient_scaling_across_fields():
    target = torch.ones(1, 9, 2, 2, 2)
    error = torch.ones_like(target)
    error[:, 0] *= 10
    pred = (target + error).requires_grad_()
    for name in ("mse", *norms.RUNS):
        loss = (
            (pred - target).square().mean()
            if name == "mse"
            else norms.objective(name, pred, target)
        )
        (grad,) = torch.autograd.grad(loss, pred)
        magnitude = grad.flatten(2).norm(dim=2)
        ratio = magnitude[0, 0] / magnitude[0, 1]
        assert ratio.item() == pytest.approx(10 if name == "mse" else 1)


def test_layout_and_endpoint_reuse():
    assert [i for group in norms.DEVICES.values() for i in group] + list(norms.EVALUATORS) == list(
        range(8)
    )
    panels = list(norms.assignments())
    assert len({(run, step) for _, run, step in panels}) == len(panels) == 120
    for gpu in norms.EVALUATORS:
        group = [(r, t) for g, r, t in panels if g == gpu]
        assert len(group) == 60 and all(sum(k == r for k, _ in group) == 20 for r in norms.RUNS)
    for _, run, step in panels:
        assert len(set(norms.grid_keys(run, step))) == 33
        assert list(norms.grid_keys(run, step, terminal=True)) == [
            f"grid/{run}/{step:06}/scores.json"
        ]
    assert norms.schedule("mae").updates == 400_000
    assert len(set(norms.fit_artifacts("rmse"))) == len(set(e5_run.artifacts("xxl-1.6m")))


def test_window_retains_failure_and_rejects_bad_clock():
    run = SimpleNamespace(
        case=exports.cohort("validation")[0],
        marker_sha256="m",
        frame=np.arange(660),
        time_s=np.arange(660) * 2e-6,
    )
    rec = {
        "sid": run.case.sid,
        "marker": "m",
        "frame": run.frame[1:4],
        "time_s": run.time_s[1:4],
        "sha256": "s",
        "origin": 0,
        "failed_lead": 3,
        "failure": "runaway",
        "standardized": np.zeros((3, 9, *GRID), dtype="f4"),
    }
    assert norm_grid.window(rec, run, "cold", "s", 10000)["generated"] == 3
    for variant in (
        {"failure": "", "failed_lead": 0},
        {"time_s": run.time_s[:3]},
        {"sha256": "other"},
    ):
        with pytest.raises(ValueError):
            norm_grid.window(rec | variant, run, "cold", "s", 10000)
    rec.update(
        frame=run.frame[-100:],
        time_s=run.time_s[-100:],
        origin=559,
        failed_lead=0,
        failure="",
        standardized=np.broadcast_to(np.float32(0), (100, 9, *GRID)),
    )
    restored = norm_grid.window(
        {k: np.asarray(v) for k, v in rec.items()}, run, "warm", "s", 400000
    )
    assert json.dumps(int(restored["generated"])) == "100"
