"""Synthetic CPU checks: standalone objectives, train-only scales and output gradients."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import m_patch
from forecast import data, e5_inputs, e5_panel, e5_probe, fghi, relative, startup
from forecast.fghi_physics import Midplane


def transforms():
    def transform(mean, std):
        return {"mean": mean, "std": std, "constant": [False] * len(mean)}

    return {
        "markers": ["a", "b"],
        "fields": transform(
            [1e19, 8e18, 0, 0, 1e32, 4e28, 1e32, 4e28, 0],
            [4e18, 2e18, 1e24, 1e23, 3e31, 2e28, 4e31, 2e28, 5],
        ),
        "geometry": transform([1, 2, 0, 0.3, 0.6] + [0] * 6, [1] * 11),
        "controls": transform([0] * 3, [1] * 3),
    }


@pytest.fixture
def info():
    sizes = [823] * 219 + [766]
    plan = replace(m_patch.schedule("m222"), updates=8, recover_every=8)
    return {
        "design": fghi._design(),
        "sizes": sizes,
        "initial_sha256": "a" * 64,
        "draw_sha256": e5_inputs.serial(sizes, plan)["8"]["draw_sha256"],
        "dy": 0.01,
        "dz": 0.5,
        "radial_std": np.linspace(0, 2, 324).reshape(9, 36).tolist(),
        "density_rms": np.full((2, 36), 1e19).tolist(),
        "temperature_variance_mean": np.arange(1, 69).reshape(2, 34).tolist(),
        "ion_heat_rms": np.linspace(0, 100, 34).tolist(),
        "mean_gradient_norms": {"mse": 1.0, "mf-h": 2.0, "mf-i": 4.0},
        "weights": {"mf-h": 0.05, "mf-i": 0.025},
    }


@pytest.mark.parametrize("run", fghi.RUNS)
def test_objective_fp32_value_gradient_recompute_and_horizon(info, run):
    scales = e5_inputs.restore_scales(transforms())
    obj = fghi.Objective(run, scales, info)
    policy = fghi.policy(run, info)
    assert policy["terms"] and policy["loss"]
    assert policy["coefficient"] == info["weights"].get(run, 1.0)
    assert len(json.dumps(policy, allow_nan=False)) < 1024
    rng = torch.Generator().manual_seed(7)
    history = torch.randn(2, 4, 9, *data.GRID, generator=rng) * 0.3
    geometry = torch.zeros(2, 11, *data.GRID)
    truth = torch.randn(2, 9, *data.GRID, generator=rng) * 0.3
    targets = truth[:, None]
    pred = history[:, -1].bfloat16().float().requires_grad_()
    error2 = (pred - truth).square()
    if run == "mf-f":
        expected = relative.relative_l2(pred, truth)
    elif run == "mf-g":
        w = 1 / (torch.tensor(info["radial_std"]).square() + 0.05**2)
        expected = (error2.mean((0, 3, 4)) * (w / w.mean())).mean()
    else:
        plane = Midplane(scales, np.array(info["density_rms"]), 0.01, 0.5)
        if run == "mf-h":
            floor = 0.05 * torch.tensor(info["temperature_variance_mean"])
            log_pred = (plane.temperature_variance(pred, geometry) + floor).log()
            log_true = (plane.temperature_variance(truth, geometry) + floor).log()
            penalty = (log_pred - log_true).square().mean()
        else:
            rms2 = torch.tensor(info["ion_heat_rms"]).square()
            delta = plane.ion_heat(pred, geometry) - plane.ion_heat(truth, geometry)
            penalty = (delta.square() / (rms2 + 0.05**2 * rms2.mean())).mean()
        expected = error2.mean() + info["weights"][run] * penalty
    (ref,) = torch.autograd.grad(expected, pred)
    for recompute in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = obj(
                lambda *args: pred.bfloat16(), history, geometry, None, targets, recompute=recompute
            )
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        torch.testing.assert_close(loss, expected)
        (grad,) = torch.autograd.grad(loss, pred)
        assert torch.isfinite(grad).all() and grad.norm() > 0
        torch.testing.assert_close(grad, ref.bfloat16().float(), rtol=0.01, atol=1e-10)
    with pytest.raises(ValueError, match="H=1"):
        obj(None, history, geometry, None, history[:, :2])
    with pytest.raises(ValueError, match="Prediction shape"):
        obj(lambda *args: pred[:, :8], history, geometry, None, targets)


def test_validate_rejects_changed_design_evidence_and_scales(info):
    fghi.validate(json.loads(json.dumps(info)))
    for change in (
        {"design": dict(info["design"], seed=99)},
        {"design": dict(info["design"], local_batch=8)},
        {"sizes": info["sizes"][::-1]},
        {"sizes": info["sizes"][:-1]},
        {"initial_sha256": "x" * 64},
        {"draw_sha256": "a" * 64},
        {"dy": True},
        {"dz": -1},
        {"density_rms": np.zeros((2, 36)).tolist()},
        {"radial_std": np.ones((9, 34)).tolist()},
        {"temperature_variance_mean": np.full((2, 34), np.nan).tolist()},
        {"ion_heat_rms": [0] * 34},
        {"ion_heat_rms": [-1] * 34},
        {"weights": {"mf-h": 0.1, "mf-i": 0.025}},
        {"mean_gradient_norms": dict(info["mean_gradient_norms"], mse=np.inf)},
        {"mean_gradient_norms": dict(info["mean_gradient_norms"], mse=0.5)},
    ):
        with pytest.raises(ValueError):
            fghi.validate(info | change)
    with pytest.raises(ValueError):
        fghi.policy("bad", info)


def test_calibrate_streams_all_frames_samples_endpoints_and_matches_per_example_norms(
    tmp_path, monkeypatch
):
    # Small spatial grid, actual E5 host/offsets and startup mixture. Avoid CUDA pinning.
    grid = (36, 2, 3)
    sizes = [104, 109]
    cases = [SimpleNamespace(prefix=p) for p in ("a", "b")]
    monkeypatch.setattr(e5_panel, "training", lambda: cases)
    monkeypatch.setattr(e5_panel, "TRAIN", 2)
    monkeypatch.setattr(fghi, "_FRAMES", sum(sizes))
    monkeypatch.setattr(data, "GRID", grid)
    cache = tmp_path / "cache"
    train = cache / "train220"
    train.mkdir(parents=True)
    (cache / "scales.json").write_text(json.dumps(transforms()))
    rng = np.random.default_rng(42)
    frames = rng.normal(size=(sum(sizes), 9, *grid)).astype("f4")
    frames[0] += 10  # included in radial stats but never in the scale target sample
    np.save(train / "frames.npy", frames)
    geo = np.zeros((2, 11, *grid), dtype="f4")
    np.savez(train / "static.npz", sizes=sizes, geo=geo, ctrl=np.zeros((2, 3), dtype="f4"))
    inputs = tmp_path / "inputs"
    for case in cases:
        folder = inputs / case.prefix / "core"
        folder.mkdir(parents=True)
        np.savez(folder / "geometry.npz", y=np.arange(25) / 8, z=np.arange(-8, 9) / 4)

    class Host(e5_probe.Host):
        def __init__(self, path, device):
            super().__init__(path, device)
            self.buffers[20] = torch.empty(20, 9, *grid)

    class Observables:
        def __init__(self, scales, density_rms, dy, dz):
            assert (dy, dz) == (0.125, 0.5)

        def temperature_variance(self, x, geometry):
            return x[:, :2, 1:-1, 0, 0].square()

        def ion_heat(self, x, geometry):
            return x[:, 2, 1:-1, 0, 0]

    calls = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.rand(1))

        def forward(self, history, geometry, controls):
            assert history.shape == (4, 4, 9, *grid) and not self.training
            assert not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu")
            calls.append(history[:, -1])
            return history[:, -1] * self.weight

    monkeypatch.setattr(e5_probe, "Host", Host)
    monkeypatch.setattr(fghi, "Midplane", Observables)
    monkeypatch.setattr(m_patch, "build", lambda name: Model())
    guards = []
    state = torch.get_rng_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        info = fghi.calibrate(
            cache=cache, inputs=inputs, guard=lambda: guards.append(1), device=torch.device("cpu")
        )
    assert torch.equal(state, torch.get_rng_state())
    assert len(guards) >= 16 and len(calls) == 16
    fghi.validate(json.loads(json.dumps(info, allow_nan=False)))
    fields = e5_inputs.restore_scales(transforms()).fields
    n = frames[:, :2] * fields.std[:2, None, None, None] + fields.mean[:2, None, None, None]
    np.testing.assert_allclose(info["radial_std"], frames.astype(float).std((0, 3, 4)))
    np.testing.assert_allclose(info["density_rms"], np.sqrt((n**2).mean((0, 3, 4))))
    sample = np.concatenate(
        [
            frames[start + np.linspace(1, size - 1, 32).round().astype(int)]
            for start, size in zip((0, sizes[0]), sizes, strict=True)
        ]
    )[:, :3, 1:-1, 0, 0].astype(float)
    variance = (sample[:, :2] ** 2).mean(0)
    heat2 = (sample[:, 2] ** 2).mean(0)
    np.testing.assert_allclose(info["temperature_variance_mean"], variance)
    np.testing.assert_allclose(info["ion_heat_rms"], np.sqrt(heat2))

    weight = torch.rand(1, generator=torch.Generator().manual_seed(17)).numpy()
    assert info["initial_sha256"] == hashlib.sha256(weight.tobytes()).hexdigest()
    base, extra = startup.streams(m_patch.schedule("m222"))
    draws = np.array(
        [startup.draw_batch(base, sizes, 8, extra=extra) for _ in range(8)], dtype="<i8"
    )
    assert info["draw_sha256"] == hashlib.sha256(draws.tobytes()).hexdigest()
    rows = (np.array([0, sizes[0]])[draws[:, 0]] + draws[:, 1]).ravel()
    np.testing.assert_array_equal(torch.cat(calls), frames[rows - 1])
    # Independent analytic derivatives per example, then arithmetic mean of L2 norms.
    p, t = frames[rows - 1] * weight, frames[rows]
    mse = 2 * (p - t) / p[0].size
    p, t = (x[:, :3, 1:-1, 0, 0].astype(float) for x in (p, t))
    v = p[:, :2] ** 2 + 0.05 * variance
    h = 4 * p[:, :2] * np.log(v / (t[:, :2] ** 2 + 0.05 * variance)) / (v * 68)
    i = 2 * (p[:, 2] - t[:, 2]) / ((heat2 + 0.05**2 * heat2.mean()) * 34)
    for name, grad in (("mse", mse), ("mf-h", h), ("mf-i", i)):
        expected = np.linalg.norm(grad.reshape(64, -1), axis=1).mean()
        assert info["mean_gradient_norms"][name] == pytest.approx(expected, rel=2e-6)
        if name != "mse":
            assert info["weights"][name] * expected == pytest.approx(
                0.1 * info["mean_gradient_norms"]["mse"], rel=2e-6
            )
    np.savez(folder / "geometry.npz", y=np.arange(25) / 8, z=np.arange(-8, 9) / 2)
    with pytest.raises(ValueError, match="Nonuniform"):
        fghi._spacing(inputs, lambda: None)
