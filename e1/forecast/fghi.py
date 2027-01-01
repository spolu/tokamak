"""One-step M222 objectives and their independent, train220-only calibration."""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import m_patch

from . import e5_inputs, e5_panel, e5_probe, e5_repeat, relative, startup
from .e5_inputs import require
from .fghi_physics import Midplane

RUNS = ("mf-f", "mf-g", "mf-h", "mf-i")
_AUX = RUNS[2:]
_FRAMES = 181003
_TARGETS = 32
_FLOOR = 0.05
_RATIO = 0.1


def _design():
    return {
        "panel": "train220",
        "frames": _FRAMES,
        "radial_statistics": "population over all frames, y and z; FP64",
        "midplane_targets_per_run": _TARGETS,
        "midplane_indices": "rint(linspace(1,n-1,32))",
        "floor_fraction": _FLOOR,
        "model": "m222",
        "initialization": "scratch_cpu",
        "seed": 17,
        "history": 4,
        "horizon": 1,
        "startup_mix": True,
        "first_draws": 8,
        "batch": 8,
        "local_batch": 4,
        "forward": "eval FP32 TF32 off",
        "optimizer_steps": 0,
        "gradient": "mean per-example L2 norm wrt standardized output",
        "gradient_ratio": _RATIO,
    }


def _draws(sizes):
    plan = m_patch.schedule("m222")
    require(
        (plan.seed, plan.batch, plan.history, plan.horizon) == (17, 8, 4, 1)
        and plan.startup_mix
        and plan.initialization == "scratch"
        and plan.sample_seed is None,
        "Changed M222 initialization or sampler",
    )
    rng, extra = startup.streams(plan)
    return np.array(
        [startup.draw_batch(rng, sizes, plan.batch, extra=extra) for _ in range(8)], dtype="<i8"
    )


def _check_sizes(sizes):
    require(
        isinstance(sizes, list)
        and len(sizes) == e5_panel.TRAIN
        and all(type(n) is int and n > 100 for n in sizes)
        and sum(sizes) == _FRAMES,
        "Expected all train220 frames",
    )


def _weights(norms):
    return {run: _RATIO * norms["mse"] / norms[run] for run in _AUX}


def _scale(run, info):
    if run == "mf-g":
        # Equal mean weight across all 9 x 36 field/radius pairs, not per field.
        weight = 1 / (np.square(info["radial_std"], dtype=np.float64) + _FLOOR**2)
        return (weight / weight.mean())[..., None, None]
    if run == "mf-h":
        return _FLOOR * np.asarray(info["temperature_variance_mean"])
    rms = np.asarray(info["ion_heat_rms"], dtype=np.float64)
    return np.sqrt(rms**2 + _FLOOR**2 * np.mean(rms**2))


def validate(info):
    """Check the frozen design, replay sampler and rederive both coefficients."""
    arrays = {
        "radial_std": (9, 36),
        "density_rms": (2, 36),
        "temperature_variance_mean": (2, 34),
        "ion_heat_rms": (34,),
    }
    require(
        isinstance(info, dict)
        and set(info)
        == {
            "design",
            "sizes",
            "initial_sha256",
            "draw_sha256",
            "dy",
            "dz",
            "mean_gradient_norms",
            "weights",
            *arrays,
        },
        "Invalid calibration fields",
    )
    require(
        json.dumps(info["design"], sort_keys=True) == json.dumps(_design(), sort_keys=True),
        "Changed calibration design",
    )
    sizes = info["sizes"]
    _check_sizes(sizes)
    require(
        isinstance(info["initial_sha256"], str)
        and re.fullmatch("[0-9a-f]{64}", info["initial_sha256"])
        and info["draw_sha256"] == hashlib.sha256(_draws(sizes).tobytes()).hexdigest(),
        "Invalid initialization or draw SHA",
    )

    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    for name in ("dy", "dz"):
        require(number(info[name]) and info[name] > 0, f"Invalid {name}")
    for name, shape in arrays.items():
        x = np.asarray(info[name], dtype=object)
        positive = name in ("density_rms", "temperature_variance_mean")
        require(
            isinstance(info[name], list)
            and x.shape == shape
            and all(number(v) and (v > 0 if positive else v >= 0) for v in x.flat),
            f"Invalid {name}",
        )
    for run in RUNS[1:]:
        scale = _scale(run, info).astype(np.float32)
        require(np.all(np.isfinite(scale) & (scale > 0)), f"Invalid {run} scale")
    norms, weights = info["mean_gradient_norms"], info["weights"]
    for values, expected in ((norms, {"mse", *_AUX}), (weights, set(_AUX))):
        require(
            isinstance(values, dict)
            and set(values) == expected
            and all(number(v) and v > 0 for v in values.values()),
            "Invalid gradient calibration",
        )
    require(weights == _weights(norms), "Changed gradient coefficients")


def policy(run, info):
    require(run in RUNS, "Unknown M222 objective")
    validate(info)
    if run == "mf-f":
        return {
            "loss": relative.NAME,
            "terms": ["standardized spatial L2 ratio per example/field"],
            "epsilon": relative.EPS,
            "coefficient": 1.0,
        }
    if run == "mf-g":
        return {
            "loss": "radial-mse",
            "terms": ["radially weighted standardized MSE"],
            "weight": "1/(radial_std^2 + 0.05^2), normalized to mean 1 over 9x36",
            "coefficient": 1.0,
        }
    temperature = run == "mf-h"
    return {
        "loss": "mse+temperature-variance" if temperature else "mse+ion-heat",
        "terms": [
            "standardized MSE",
            "MSE of log(temperature variance + floor)"
            if temperature
            else "MSE of signed ion heat / scale",
        ],
        "coefficient": info["weights"][run],
        "regularization": (
            "floor = 0.05 * training mean variance (eV^2) per species/radius"
            if temperature
            else "scale = hypot(radial RMS, 0.05 * global RMS) of instantaneous heat (kW/m^2)"
        ),
        "reciprocal": "n/(n^2 + (0.05 * radial density RMS)^2)",
        "midplane": "z=8, x=1:35, Jacobian-weighted trapezoid over y",
    }


def _auxiliary(run, physics, scale, pred, truth, geometry):
    if run == "mf-h":
        variance = physics.temperature_variance
        delta = (variance(pred, geometry) + scale).log() - (variance(truth, geometry) + scale).log()
    else:
        heat = physics.ion_heat
        delta = (heat(pred, geometry) - heat(truth, geometry)) / scale
    return delta.square().flatten(1).mean(1)


class Objective:
    def __init__(self, run, scales, info):
        self.run = run
        self.coefficient = policy(run, info)["coefficient"]
        if run != "mf-f":
            self.scale = torch.tensor(_scale(run, info), dtype=torch.float32)
        if run in _AUX:
            self.physics = Midplane(scales, np.asarray(info["density_rms"]), info["dy"], info["dz"])

    def __call__(self, model, history, geometry, controls, targets, *, recompute=False):
        if history.ndim != 6 or targets.shape != (history.shape[0], 1, *history.shape[2:]):
            raise ValueError("Expected H=1 targets shaped [batch,1,9,x,y,z]")
        if recompute:
            pred = checkpoint(model, history, geometry, controls, use_reentrant=False)
        else:
            pred = model(history, geometry, controls)
        with torch.autocast(pred.device.type, enabled=False):
            pred, truth = pred.float(), targets[:, 0].float()
            require(pred.shape == truth.shape, "Prediction shape mismatch")
            if self.run == "mf-f":
                return relative.relative_l2(pred, truth)
            if self.scale.device != pred.device:
                with torch.inference_mode(False):
                    self.scale = self.scale.to(pred.device)
            if self.run == "mf-g":
                return ((pred - truth).square() * self.scale).mean()
            aux = _auxiliary(self.run, self.physics, self.scale, pred, truth, geometry)
            return F.mse_loss(pred, truth) + self.coefficient * aux.mean()


def _spacing(inputs, guard):
    spacing = None
    for case in e5_panel.training():
        guard()
        with np.load(inputs / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            y, z = g["y"], g["z"]
        dy, dz = float(y[1] - y[0]), float(z[9] - z[7])
        require(
            min(dy, dz) > 0
            and np.isfinite([dy, dz]).all()
            and abs(z[8]) <= 1e-8
            and np.allclose(np.diff(y), dy, rtol=1e-5, atol=0)
            and (spacing is None or spacing == (dy, dz)),
            "Nonuniform train220 dy or midplane two-cell dz",
        )
        spacing = dy, dz
    return spacing


def _radial(host, scales, guard):
    # Merge centered population moments, in units of frames (equal y,z counts).
    mean = m2 = 0.0
    for start in range(0, len(host.frames), 128):
        guard()
        block = host.frames[start : start + 128].to(host.device)
        var, center = torch.var_mean(block.double(), dim=(0, 3, 4), correction=0)
        n = len(block)
        delta = center - mean
        m2 = m2 + var * n + delta.square() * (start * n / (start + n))
        mean = mean + delta * (n / (start + n))
    std = (m2 / len(host.frames)).sqrt().cpu().numpy()
    n_std = scales.fields.std[:2, None]
    n_mean = scales.fields.mean[:2, None] + mean[:2].cpu().numpy() * n_std
    return std, np.hypot(n_mean, std[:2] * n_std)


def _midplane(host, physics, guard):
    variance = heat2 = 0.0
    start = 0
    for i, size in enumerate(host.sizes):
        guard()
        targets = np.rint(np.linspace(1, size - 1, _TARGETS)).astype(np.int64)
        x = host.frames[start + targets].to(host.device)
        geometry = host.geo[i : i + 1].expand(_TARGETS, -1, -1, -1, -1)
        variance = variance + physics.temperature_variance(x, geometry).double().sum(0)
        heat2 = heat2 + physics.ion_heat(x, geometry).double().square().sum(0)
        start += size
    count = len(host.sizes) * _TARGETS
    return (variance / count).tolist(), (heat2 / count).sqrt().tolist()


def _gradient_norms(host, physics, info, draws, guard):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = m_patch.build("m222")
    initial = hashlib.sha256()
    for p in model.parameters():
        initial.update(p.detach().numpy().tobytes())
    model.to(host.device).eval()
    scales = {
        run: torch.tensor(_scale(run, info), dtype=torch.float32, device=host.device)
        for run in _AUX
    }
    norms = {key: [] for key in ("mse", *_AUX)}
    for draw in draws:
        for rank in range(2):
            guard()
            history, geo, ctrl, targets = host.batch(*e5_probe.partition(draw, 2, rank, 8))
            with torch.no_grad():
                pred = model(history, geo, ctrl).float()
            pred.requires_grad_()
            truth = targets[:, 0]
            losses = {"mse": (pred - truth).square().flatten(1).mean(1)}
            for run in _AUX:
                losses[run] = _auxiliary(run, physics, scales[run], pred, truth, geo)
            # Sum independent examples: a batch mean would divide every gradient by four.
            for key, loss in losses.items():
                (grad,) = torch.autograd.grad(loss.sum(), pred)
                norms[key].append(torch.linalg.vector_norm(grad.flatten(1), dim=1))
    means = {k: torch.cat(v).double().mean().item() for k, v in norms.items()}
    require(all(math.isfinite(x) and x > 0 for x in means.values()), "Invalid gradient norms")
    return initial.hexdigest(), means


def calibrate(*, cache: Path, inputs: Path, guard, device: torch.device) -> dict:
    """Run once in a separate process before the probe. No optimizer or output files."""
    guard()
    if device.type == "cuda":
        e5_repeat.configure()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    scales = e5_inputs.restore_scales(json.loads((cache / "scales.json").read_text()))
    require(len(scales.markers) == e5_panel.TRAIN, "Expected train220 scales")
    host = e5_probe.Host(cache / "train220", device)
    _check_sizes(host.sizes)
    draws = _draws(host.sizes)
    dy, dz = _spacing(inputs, guard)
    with torch.autocast(device.type, enabled=False):
        radial_std, density_rms = _radial(host, scales, guard)
        physics = Midplane(scales, density_rms, dy, dz)
        variance, heat = _midplane(host, physics, guard)
        info = {
            "design": _design(),
            "sizes": host.sizes,
            "draw_sha256": hashlib.sha256(draws.tobytes()).hexdigest(),
            "dy": dy,
            "dz": dz,
            "radial_std": radial_std.tolist(),
            "density_rms": density_rms.tolist(),
            "temperature_variance_mean": variance,
            "ion_heat_rms": heat,
        }
        initial, norms = _gradient_norms(host, physics, info, draws, guard)
    info.update(initial_sha256=initial, mean_gradient_norms=norms, weights=_weights(norms))
    validate(info)
    return info
