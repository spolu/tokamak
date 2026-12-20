"""E3-2 inference interface. No target tensor, reset path or training code."""

import os
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from forecast.exports import cohort

from .inputs import HISTORY, STEPS, origin

RMS_STOP = 100.0  # Numerical runaway in standardized coordinates, not a physical tolerance.


def stop_reason(frame):
    if not np.isfinite(frame).all():
        return "nonfinite"
    rms2 = np.mean(frame.astype("f8").reshape(len(frame), -1) ** 2, axis=1)
    return "runaway" if np.any(rms2 > RMS_STOP**2) else ""


@torch.inference_mode()
def generate(model, initial, geometry, controls, guard):
    """Single trajectory. Retain the offending frame, but never feed it back."""
    if len(initial) != HISTORY or model.training:
        raise ValueError("Need four frames and evaluation mode")
    history = initial.clone()
    outputs = []
    reason = ""
    for _ in range(STEPS):
        guard()
        prediction = model(history[None], geometry[None], controls[None])
        if prediction.shape != (1, *initial.shape[1:]) or prediction.dtype != torch.float32:
            raise ValueError("Unexpected output contract")
        outputs.append(prediction[0].cpu().numpy().copy())
        reason = stop_reason(outputs[-1])
        if reason:
            break
        history = torch.cat((history[1:], prediction))
    return np.stack(outputs), reason


def replay(model, panel, run, guard):
    """Only the final four frames of A can enter the network. FP32, no autocast."""
    i = cohort("validation").index(run.case)
    if panel.validation[i] != run.marker_sha256:
        raise ValueError("Unmatched input")
    name, sha = model.endpoint
    start = origin(run.frame, run.time_s, run.revision)
    device = next(model.parameters()).device
    if device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Disable TF32 for E3 replay")
    scales = panel.scales

    def tensor(transform, values, axis):
        return torch.from_numpy(transform.apply(values, axis)).to(device)

    history = tensor(scales.fields, run.fields[start + 1 - HISTORY : start + 1], 1)
    geometry = tensor(scales.geometry, run.geometry, 0)
    controls = tensor(scales.controls, run.controls, 0)
    with torch.autocast(device.type, enabled=False):
        z, reason = generate(model, history, geometry, controls, guard)
    sl = slice(start + 1, start + 1 + len(z))
    return {
        "checkpoint": name,
        "sha256": sha,
        "sid": run.case.sid,
        "marker": run.marker_sha256,
        "origin": run.frame[start],
        "origin_s": run.time_s[start],
        "frame": run.frame[sl],
        "time_s": run.time_s[sl],
        "standardized": z,
        "failure": reason,
        "failed_lead": len(z) if reason else 0,
    }


def save(path, record):
    """Only publish complete private files. Never overwrite another attempt."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        np.savez(tmp, **record)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)
