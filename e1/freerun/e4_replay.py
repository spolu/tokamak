"""E4-B2: autonomous FP32 replay with a separate M3 output record."""

import json

import numpy as np
import torch

from forecast import e4_fields, exports, moment13
from forecast.e5_inputs import require
from nullstart.replay import initial

from . import inputs, runner, startup


@torch.inference_mode()
def evolve(model, history, geo, ctrl, steps, guard):
    arm = model.arm
    require(
        not model.training
        and history.shape == (8, arm.inputs, *model.grid)
        and history.dtype == torch.float32
        and torch.isfinite(history).all()
        and 1 <= steps <= 1100
        and (not history.is_cuda or not torch.backends.cuda.matmul.allow_tf32),
        "E4-B2 replay state",
    )
    out = np.empty((steps, 9 + arm.count, *model.grid), dtype=np.float32)
    with torch.autocast(history.device.type, enabled=False):
        for j in range(steps):
            guard()
            pred = model(history[None], geo[None], ctrl[None])
            require(
                pred.shape == (1, *out.shape[1:]) and pred.dtype == torch.float32,
                "E4-B2 output contract",
            )
            out[j] = pred[0].cpu().numpy()
            failure = runner.stop_reason(out[j])
            if failure:
                return out[: j + 1], failure
            history = torch.cat((history[1:], pred[:, : arm.inputs]), dim=0)
    return out, ""


def predict(model, root, run, panel, guard):
    """Panel.load authenticated the native 3D arrays; take only the observed M3 slots."""
    arm = model.arm
    require(
        panel.validation[exports.cohort("validation").index(run.case)] == run.marker_sha256
        and e4_fields.ARMS[model.endpoint[0]] == arm,
        "E4-B2 replay identity",
    )
    startup.support(run.frame, run.time_s, run.revision)
    device = next(model.parameters()).device
    scale = panel.scales
    geo = torch.from_numpy(scale.geometry.apply(run.geometry, 0)).to(device)
    ctrl = torch.from_numpy(scale.controls.apply(run.controls, 0)).to(device)
    if arm.feedback:
        path = root / run.case.prefix / "extended"
        cols = moment13.columns(json.loads((path / "index.json").read_bytes()))
        raw = np.load(path / "fields.npy", mmap_mode="r", allow_pickle=False)
        extra = e4_fields.scales(model.m3_info, arm)

    def start(cold):
        t = 0 if cold else inputs.origin(run.frame, run.time_s, run.revision)
        sl = slice(max(0, t - 7), t + 1)
        z = scale.fields.apply(run.fields[sl], 1)
        if arm.feedback:
            m3 = raw[sl][:, cols[arm.start : arm.stop]]
            z = np.concatenate((z, extra.apply(m3, 1)), axis=1)
        obs = torch.from_numpy(z).to(device)
        history = initial(obs[0], 8) if cold else obs
        steps = len(run.frame) - 1 if cold else inputs.STEPS
        out, reason = evolve(model, history, geo, ctrl, steps, guard)
        span = slice(t + 1, t + 1 + len(out))
        return {
            "sid": run.case.sid,
            "marker": run.marker_sha256,
            "checkpoint": model.endpoint[0],
            "sha256": model.endpoint[1],
            "start": "cold" if cold else "warm",
            "history": np.array([-1] * 7 + [0]) if cold else run.frame[sl],
            "origin": t,
            "origin_s": run.time_s[t],
            "frame": run.frame[span],
            "time_s": run.time_s[span],
            "revision": run.revision[span],
            "standardized": out[:, :9],
            "standardized_m3": out[:, 9:],
            "m3_fields": np.asarray(arm.fields),
            "failure": reason,
            "failed_lead": len(out) if reason else 0,
        }

    return {"cold": start(True), "warm": start(False)}
