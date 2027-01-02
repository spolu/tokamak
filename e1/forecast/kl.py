"""M222 K/L: balance MSE and relative L2 at initialization, then add realizability."""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import m_patch

from . import e5_panel, e5_probe, e5_repeat, relative, startup
from .e5_inputs import require
from .realizability import Realizability

RUNS = ("mk-k", "mk-l")
ALPHA = {"mk-k": 0.5, "mk-l": 1.0}
_FRAMES = 181003


def _design():
    return {
        "panel": "train220",
        "frames": _FRAMES,
        "model": "m222",
        "initialization": "scratch_cpu",
        "seed": 17,
        "history": 4,
        "horizon": 1,
        "startup_mix": True,
        "first_draws": 8,
        "batch": 8,
        "local_batch": 2,
        "forward": "eval FP32 TF32 off",
        "optimizer_steps": 0,
        "gradient": "mean per-example L2 norm wrt standardized output",
        "epsilon": relative.EPS,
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


def _coefficient(norms):
    require(
        isinstance(norms, dict)
        and set(norms) == {"mse", "relative"}
        and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in norms.values()),
        "Invalid gradient norms",
    )
    ratio = norms["mse"] / norms["relative"]
    require(math.isfinite(ratio) and ratio > 0, "Invalid gradient ratio")
    return ratio


def validate(info):
    """Replay the calibration draws and rederive the frozen coefficient."""
    require(
        isinstance(info, dict)
        and set(info)
        == {
            "design",
            "sizes",
            "initial_sha256",
            "draw_sha256",
            "mean_gradient_norms",
            "coefficient",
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
    require(
        type(info["coefficient"]) is float
        and info["coefficient"] == _coefficient(info["mean_gradient_norms"]),
        "Changed gradient coefficient",
    )


class Objective:
    def __init__(self, run, scales, info):
        require(run in RUNS, "Unknown M222 objective")
        validate(info)
        self.run = run
        self.alpha = ALPHA[run]
        self.coefficient = info["coefficient"]
        self.realizability = Realizability(scales)

    def __call__(self, model, history, geometry, controls, targets, *, recompute=False):
        require(not recompute, "K/L do not support recomputation")
        require(
            history.ndim == 6 and history.shape[1] == 4 and targets.shape == history[:, :1].shape,
            "Expected C=4 and H=1 targets shaped [batch,1,9,x,y,z]",
        )
        pred = model(history, geometry, controls)
        with torch.autocast(pred.device.type, enabled=False):
            pred, truth = pred.float(), targets[:, 0].float()
            require(pred.shape == truth.shape, "Prediction shape mismatch")
            fit = self.alpha * self.coefficient * relative.relative_l2(pred, truth)
            if self.alpha != 1.0:
                fit = (1 - self.alpha) * F.mse_loss(pred, truth) + fit
            return fit + self.realizability.penalty(pred)


def _gradient_norms(host, draws, guard):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = m_patch.build("m222")
    initial = hashlib.sha256()
    for p in model.parameters():
        initial.update(p.detach().numpy().tobytes())
    model.to(host.device).eval().requires_grad_(False)
    norms = {"mse": [], "relative": []}
    for draw in draws:
        for rank in range(4):
            guard()
            history, geo, ctrl, targets = host.batch(*e5_probe.partition(draw, 4, rank, 8))
            with torch.no_grad():
                pred = model(history, geo, ctrl).float()
            pred.requires_grad_()
            truth = targets[:, 0].float()
            for key, loss in (("mse", F.mse_loss), ("relative", relative.relative_l2)):
                # Undo only the batch mean: each example retains its own field/grid reduction.
                (grad,) = torch.autograd.grad(loss(pred, truth) * len(pred), pred)
                norms[key].append(torch.linalg.vector_norm(grad.flatten(1), dim=1))
    return initial.hexdigest(), {k: torch.cat(v).double().mean().item() for k, v in norms.items()}


def calibrate(*, cache: Path, inputs: Path, guard, device: torch.device) -> dict:
    """Use only packed train220. The common calibration API also passes unused raw inputs."""
    guard()
    if device.type == "cuda":
        e5_repeat.configure()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    host = e5_probe.Host(cache / "train220", device)
    _check_sizes(host.sizes)
    draws = _draws(host.sizes)
    with torch.autocast(device.type, enabled=False):
        initial, norms = _gradient_norms(host, draws, guard)
    info = {
        "design": _design(),
        "sizes": host.sizes,
        "initial_sha256": initial,
        "draw_sha256": hashlib.sha256(draws.tobytes()).hexdigest(),
        "mean_gradient_norms": norms,
        "coefficient": _coefficient(norms),
    }
    validate(info)
    return info
