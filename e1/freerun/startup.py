"""E3B · Free evolution from fixed startup histories. No test cases or optimization."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from e0 import reference

from forecast.exports import cohort, digest

from . import inputs, runner, setup, startup_metrics

MODEL = "faft-zero-xl-1m"
STARTS = {"cold": (0, 0, 0, 0), "short": (0, 1, 2, 3), "long": (47, 48, 49, 50)}
LIMIT = 1000


def support(frame, time_s, revision):
    """Check native ages, including frame 500, without moving the A/B pair across a switch."""
    end = min(len(frame) - 1, LIMIT)
    if end < 500 or not np.array_equal(frame[: end + 1], np.arange(end + 1)):
        raise ValueError("Missing startup support")
    reference.last_pair(frame[: end + 1], time_s[: end + 1])
    reference.reference_revision(revision[:500], frame[:500])
    return end


def outputs():
    files = []
    for case in cohort("validation"):
        files.extend(f"{start}/{case.sid}.npz" for start in STARTS)
        files.append(f"metrics/{case.sid}.npz")
    return (*files, "index.json")


@torch.inference_mode()
def evolve(model, initial, geometry, controls, steps, guard):
    """Single trajectory, FP32. Count the first failed output but never feed it back."""
    history = getattr(model, "history", inputs.HISTORY)
    if (
        model.training
        or history not in (4, 8)
        or len(initial) != history
        or not 1 <= steps <= LIMIT
    ):
        raise ValueError("Expected matching history and a bounded inference horizon")
    if initial.dtype != torch.float32 or not torch.isfinite(initial).all():
        raise ValueError("Invalid startup fields")
    if initial.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("TF32 enabled")
    history = initial.clone()
    result = np.empty((steps, *initial.shape[1:]), dtype=np.float32)
    with torch.autocast(device_type=initial.device.type, enabled=False):
        for i in range(steps):
            guard()
            y = model(history[None], geometry[None], controls[None])
            if y.shape != (1, *initial.shape[1:]) or y.dtype != torch.float32:
                raise ValueError("Changed output contract")
            result[i] = y[0].cpu().numpy()
            reason = runner.stop_reason(result[i])
            if reason:
                return result[: i + 1], reason
            history = torch.cat((history[1:], y))
    return result, ""


def replay(model, run, panel, start, guard):
    cases = cohort("validation")
    if run.marker_sha256 != panel.validation[cases.index(run.case)]:
        raise ValueError("Wrong validation marker")
    if model.endpoint != (MODEL, inputs.endpoints()[MODEL]["sha256"]):
        raise ValueError("Wrong reference checkpoint")
    end = support(run.frame, run.time_s, run.revision)
    indices = list(STARTS[start])
    origin = indices[-1]
    device = next(model.parameters()).device
    scales = panel.scales

    def tensor(transform, values, axis):
        return torch.from_numpy(transform.apply(values, axis)).to(device)

    z, failure = evolve(
        model,
        tensor(scales.fields, run.fields[indices], 1),
        tensor(scales.geometry, run.geometry, 0),
        tensor(scales.controls, run.controls, 0),
        end - origin,
        guard,
    )
    sl = slice(origin + 1, origin + 1 + len(z))
    return {
        "sid": run.case.sid,
        "marker": run.marker_sha256,
        "checkpoint": MODEL,
        "sha256": model.endpoint[1],
        "start": start,
        "history": np.array(indices),
        "origin": origin,
        "origin_s": run.time_s[origin],
        "frame": run.frame[sl],
        "time_s": run.time_s[sl],
        "revision": run.revision[sl],
        "standardized": z,
        "failure": failure,
        "failed_lead": len(z) if failure else 0,
    }


def launch(root: Path, weights: Path, dest: Path, guard, publish, log):
    """Publish the single continuous trajectory per start, then its private summary per case."""
    guard()
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one CUDA device")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rules = setup.frozen()
    panel = inputs.prepare(root)
    model = inputs.restore(weights, MODEL, panel).to("cuda")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    log("verified inputs and checkpoint", MODEL)
    index = {}
    for case in cohort("validation"):
        guard()
        run = panel.load(root, case)
        end = support(run.frame, run.time_s, run.revision)
        with np.load(root / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            geo = {k: g[k] for k in ("x", "y", "z", "bmag", "b_i", "jacobgeo")}
        metrics = startup_metrics.reference_data(run, end, geo, STARTS, panel.scales.fields)
        for start in STARTS:
            key = f"{start}/{case.sid}.npz"
            then = time.monotonic()
            record = replay(model, run, panel, start, guard)
            elapsed = time.monotonic() - then
            runner.save(dest / key, record)
            publish(key)
            row = startup_metrics.evaluate(record, metrics, geo, panel.scales.fields, rules)
            index[key] = {**row, "seconds": elapsed}
            log(
                key,
                "last valid frame",
                row["last"],
                row["failure"] or "complete",
                round(elapsed, 2),
            )
            del record
        key = f"metrics/{case.sid}.npz"
        runner.save(dest / key, metrics)
        publish(key)
        del run, metrics
    if set(index) != {k for k in outputs() if not k.startswith("metrics/") and k.endswith(".npz")}:
        raise ValueError("Incomplete panel")
    info = {
        "experiment": "E3B",
        "checkpoint": MODEL,
        "sha256": model.endpoint[1],
        "setup": digest(setup.FREEZE),
        "starts": STARTS,
        "gpu": torch.cuda.get_device_name(),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "trajectories": index,
    }
    with (dest / "index.json").open("x") as out:
        json.dump(info, out, sort_keys=True, allow_nan=False)
    publish("index.json")
    return len(index)
