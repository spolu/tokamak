"""Synthetic CPU checks for K/L layout, objectives and frozen initialization gradients."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch

import m_kl as m
import m_patch
from forecast import data, e5_inputs, e5_probe, e5_run, kl, model, relative, training
from forecast.realizability import Realizability


@pytest.fixture
def info():
    sizes = [823] * 219 + [766]
    plan = replace(m.schedule("mk-k"), updates=8, recover_every=8)
    return {
        "design": kl._design(),
        "sizes": sizes,
        "initial_sha256": "a" * 64,
        "draw_sha256": e5_inputs.serial(sizes, plan)["8"]["draw_sha256"],
        "mean_gradient_norms": {"mse": 1.0, "relative": 4.0},
        "coefficient": 0.25,
    }


@pytest.fixture
def scales():
    values = {"markers": ["test"] * 220}
    for key, n in [("fields", 9), ("geometry", 11), ("controls", 3)]:
        values[key] = {"mean": [0] * n, "std": [1] * n, "constant": [False] * n}
    return values


def test_roster_slices_and_initialization():
    panel = m.Panel()
    assert tuple(panel.RUNS) == m.RUNS == ("mk-k", "mk-l")
    assert panel.groups == (m.RUNS,) and not panel.SEQUENTIAL and panel.DETERMINISTIC
    assert panel.LOSSES == {"mk-k": "mse+relative+realizability", "mk-l": "relative+realizability"}
    assert panel.DEVICES == {"mk-k": (0, 1, 2, 3), "mk-l": (4, 5, 6, 7)}
    with pytest.raises(ValueError):
        panel.schedule("m222")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        original = m_patch.build("m222").state_dict()
        for run in m.RUNS:
            plan = panel.schedule(run)
            assert plan == m_patch.schedule("m222") and plan.startup_mix
            assert (plan.updates, plan.seed, plan.batch, plan.history, plan.horizon) == (
                400_000,
                17,
                8,
                4,
                1,
            )
            assert panel.RUNS[run] == (run, 3_200_000)
            for rank in range(4):
                assert panel.rank_slice(run, rank) == slice(rank * 2, rank * 2 + 2)
            for bad in (-1, 4, True):
                with pytest.raises(ValueError):
                    panel.rank_slice(run, bad)
            torch.random.default_generator.manual_seed(plan.seed)
            net = panel.build(run)
            assert net.patch == (2, 2, 2) and net.tokens == (18, 12, 8)
            assert sum(p.numel() for p in net.parameters()) == panel.PARAMETERS[run] == 3_615_240
            assert all(torch.equal(v, original[k]) for k, v in net.state_dict().items())


@pytest.mark.parametrize("run", m.RUNS)
def test_bind_once_and_policy(run, info, scales, tmp_path, monkeypatch):
    for module in (training, e5_probe, e5_run):
        monkeypatch.setattr(module, "rollout_loss", model.rollout_loss)
    for module in (e5_probe, e5_run):
        monkeypatch.setattr(module, "e5", m_patch.reference)
    panel = m.Panel()
    raw = json.dumps(info, indent=2).encode()
    (tmp_path / "kl.json").write_bytes(raw)
    (tmp_path / "cache").mkdir()
    path = tmp_path / "cache/scales.json"
    path.write_text(json.dumps(scales | {"markers": []}))
    with pytest.raises(ValueError, match="training panel"):
        panel.bind(run, work=tmp_path)
    path.write_text(json.dumps(scales))
    panel.bind(run, work=tmp_path)
    assert e5_run.e5 is e5_probe.e5 is panel
    assert e5_probe.rollout_loss is training.rollout_loss is e5_run.rollout_loss
    obj = e5_run.rollout_loss
    assert isinstance(obj, kl.Objective) and obj.run == run
    policy = panel.KL_POLICY
    assert policy == m.policy(run, info, hashlib.sha256(raw).hexdigest())
    assert policy["calibration_sha256"] == hashlib.sha256(raw).hexdigest()
    assert policy["objective"] == panel.OBJECTIVE == m.LOSSES[run]
    assert policy["alpha"] == obj.alpha == (0.5 if run == "mk-k" else 1.0)
    assert policy["coefficient"] == obj.coefficient == info["coefficient"]
    assert policy["epsilon"] == relative.EPS
    assert policy["penalty"]["weight"] == obj.realizability.weight == 1.0
    assert "base" not in policy["penalty"]
    assert len(set(e5_run.artifacts(run))) == 958
    with pytest.raises(ValueError, match="lane"):
        panel.build(next(name for name in m.RUNS if name != run))
    with pytest.raises(ValueError, match="bound"):
        panel.bind(run, work=tmp_path)


@pytest.mark.parametrize("run", m.RUNS)
def test_fp32_components_and_gradient_no_recomputation(run, info, scales, monkeypatch):
    scales = e5_inputs.restore_scales(scales)
    obj = kl.Objective(run, scales, info)
    rng = torch.Generator().manual_seed(7)
    history = torch.randn(2, 4, 9, 2, 3, 4, generator=rng)
    truth = torch.randn(2, 9, 2, 3, 4, generator=rng)
    pred = history[:, -1].bfloat16().requires_grad_()
    output = pred.float()
    fit = info["coefficient"] * relative.relative_l2(output, truth)
    if run == "mk-k":
        fit = 0.5 * (fit + (output - truth).square().mean())
    else:
        monkeypatch.setattr(kl.F, "mse_loss", lambda *args: pytest.fail("L computed MSE"))
    expected = fit + Realizability(scales).penalty(output)
    (ref,) = torch.autograd.grad(expected, pred)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = obj(lambda *args: pred, history, None, None, truth[:, None])
    assert actual.dtype == torch.float32 and torch.isfinite(actual)
    torch.testing.assert_close(actual, expected)
    (grad,) = torch.autograd.grad(actual, pred)
    torch.testing.assert_close(grad, ref, rtol=0, atol=0)
    with pytest.raises(ValueError, match="H=1"):
        obj(None, history, None, None, history[:, :2])
    with pytest.raises(ValueError, match="C=4"):
        obj(None, history[:, :3], None, None, truth[:, None])
    with pytest.raises(ValueError, match="recomputation"):
        obj(None, history, None, None, truth[:, None], recompute=True)
    with pytest.raises(ValueError, match="Prediction shape"):
        obj(lambda *args: pred[:, :8], history, None, None, truth[:, None])


def test_validate_rejects_bad_evidence(info):
    kl.validate(json.loads(json.dumps(info)))
    for change in (
        {"extra": 1},
        {"design": dict(info["design"], seed=99)},
        {"design": dict(info["design"], local_batch=4)},
        {"sizes": info["sizes"][::-1]},
        {"sizes": info["sizes"][:-1]},
        {"initial_sha256": "x" * 64},
        {"draw_sha256": "a" * 64},
        {"mean_gradient_norms": {"mse": 1.0}},
        {"mean_gradient_norms": {"mse": True, "relative": 4.0}},
        {"mean_gradient_norms": {"mse": float("inf"), "relative": 4.0}},
        {"mean_gradient_norms": {"mse": 1.0, "relative": 0.0}},
        {"mean_gradient_norms": {"mse": 1.0, "relative": 2.0}},
        {"coefficient": 1.0},
    ):
        with pytest.raises(ValueError):
            kl.validate(info | change)
    with pytest.raises(ValueError):
        m.policy("mf-f", info, "a" * 64)
    with pytest.raises(ValueError):
        m.policy("mk-k", info, "invalid")


def test_calibrate_packed_train_only_and_analytic_output_gradients(info, tmp_path, monkeypatch):
    grid = (1, 1, 2)
    monkeypatch.setattr(data, "GRID", grid)
    sizes = info["sizes"]
    train = tmp_path / "train220"
    train.mkdir()
    frames = np.random.default_rng(42).standard_normal((sum(sizes), 9, *grid), dtype=np.float32)
    frames[:, 8] *= 1e-6  # Exercise the original relative-L2 epsilon.
    np.save(train / "frames.npy", frames)
    np.savez(
        train / "static.npz",
        sizes=sizes,
        geo=np.zeros((220, 11, *grid), dtype="f4"),
        ctrl=np.zeros((220, 3), dtype="f4"),
    )

    class Host(e5_probe.Host):
        def __init__(self, path, device):
            super().__init__(path, device)
            self.buffers[10] = torch.empty(10, 9, *grid)  # No CUDA pinning.

    calls = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.rand(1))

        def forward(self, history, geometry, controls):
            assert history.shape == (2, 4, 9, *grid) and not self.training
            assert not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
            assert not self.weight.requires_grad and self.weight.grad is None
            calls.append(history[:, -1])
            return history[:, -1] * self.weight

    monkeypatch.setattr(e5_probe, "Host", Host)
    monkeypatch.setattr(m_patch, "build", lambda name: Model())
    monkeypatch.setattr(torch.optim, "AdamW", lambda *args, **kwargs: pytest.fail("optimizer"))
    guards = []
    state = torch.get_rng_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = kl.calibrate(
            cache=tmp_path,
            inputs=tmp_path / "missing",
            guard=lambda: guards.append(1),
            device=torch.device("cpu"),
        )
    assert torch.equal(state, torch.get_rng_state())
    assert len(guards) >= 32 and len(calls) == 32
    kl.validate(json.loads(json.dumps(actual, allow_nan=False)))
    weight = torch.rand(1, generator=torch.Generator().manual_seed(17)).numpy()
    assert actual["initial_sha256"] == hashlib.sha256(weight.tobytes()).hexdigest()
    assert actual["draw_sha256"] == info["draw_sha256"]
    draws = kl._draws(sizes)
    rows = (np.cumsum([0, *sizes[:-1]])[draws[:, 0]] + draws[:, 1]).ravel()
    np.testing.assert_array_equal(torch.cat(calls), frames[rows - 1])
    truth = frames[rows].reshape(64, 9, -1).astype(float)
    error = (frames[rows - 1] * weight).reshape(64, 9, -1) - truth
    mse_grad = 2 * error / error[0].size
    direction = error / np.linalg.norm(error, axis=2, keepdims=True)
    rel_grad = direction / (9 * (np.linalg.norm(truth, axis=2, keepdims=True) + relative.EPS))
    expected = {
        name: np.linalg.norm(g.reshape(64, -1), axis=1).mean()
        for name, g in (("mse", mse_grad), ("relative", rel_grad))
    }
    assert actual["mean_gradient_norms"] == pytest.approx(expected, rel=2e-6)
    assert actual["coefficient"] == pytest.approx(expected["mse"] / expected["relative"], rel=2e-6)
