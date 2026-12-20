"""E3-2 only: A/B references and one immutable C per endpoint and validation origin."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from e0 import floor

from forecast.exports import MARKER, REFERENCE, cohort, digest, manifest, verify_file

from . import inputs, runner, score, setup
from .diagnostics import first_crossing
from .inputs import STEPS

PRIORITY = ("faft-zero-xl-1m", "faft-zero-l-1m")


def order():
    return (*PRIORITY, *(name for name in inputs.endpoints() if name not in PRIORITY))


def outputs():
    return (
        "baseline.json",
        *(f"{name}/{case.sid}.npz" for name in order() for case in cohort("validation")),
        "index.json",
    )


def decorrelation(last, future):
    """Direct Gkeyll autocorrelation from the last A frame. No model predictions."""
    if len(future) != STEPS or last.shape != future.shape[1:]:
        raise ValueError("Wrong Gkeyll window")

    def centered(x):
        return x - x.mean(axis=2, keepdims=True, dtype=np.float64)

    def dot(a, b):
        return np.mean(a * b, axis=(1, 2, 3))

    a = centered(last)
    norm = np.sqrt(dot(a, a))
    trace = []
    for frame in future:
        b = centered(frame)
        top = dot(a, b)
        bottom = norm * np.sqrt(dot(b, b))
        trace.append([float(x / y) if y > 0 else None for x, y in zip(top, bottom, strict=True)])
    return {"rho": trace, "crossings": [first_crossing(s) for s in zip(*trace, strict=True)]}


def check_pair(actual, expected):
    """Reject schema, support and flag changes, allowing only numerical roundoff."""
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Changed E0 metrics")
        for key in expected:
            check_pair(actual[key], expected[key])
    elif expected is None or isinstance(expected, (bool, int)):
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError("Changed E0 support or flag")
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0, equal_nan=False)


def reference_pair(folder, case, rules):
    path = folder / REFERENCE
    objects = manifest((folder / MARKER).read_bytes(), case, reference=True)
    verify_file(path, objects[REFERENCE])
    with np.load(path, allow_pickle=False) as archive:
        cut = floor.moment_run(archive)
    return floor.pair(cut, rules["thresholds"])


def baseline(root, run, rules):
    folder = root / run.case.prefix
    with np.load(folder / "core/geometry.npz", allow_pickle=False) as geometry:
        base = score.baseline(run, geometry, rules)
    check_pair(base["pair"], reference_pair(folder, run.case, rules))
    i = inputs.origin(run.frame, run.time_s, run.revision)
    return {
        "origin": int(run.frame[i]),
        "origin_s": float(run.time_s[i]),
        "marker": base["marker"],
        "pair": base["pair"],
        "decorrelation": decorrelation(run.fields[i], run.fields[i + 1 :]),
    }


def trajectory(model, panel, run, dest, guard):
    name, sha = model.endpoint
    key = f"{name}/{run.case.sid}.npz"
    path = dest / key
    if path.exists():
        raise FileExistsError(key)
    started = time.monotonic()
    record = runner.replay(model, panel, run, guard)
    elapsed = time.monotonic() - started
    runner.save(path, record)
    with np.load(path, allow_pickle=False) as archive:
        z, reason = score.unpack(archive, run, name)
        np.testing.assert_array_equal(z, record["standardized"])
    return key, {
        "checkpoint": name,
        "sha256": sha,
        "sid": run.case.sid,
        "marker": run.marker_sha256,
        "origin": int(record["origin"]),
        "steps": len(z),
        "failure": reason,
        "failed_lead": record["failed_lead"],
        "elapsed_s": elapsed,
    }


def launch(root: Path, weights: Path, dest: Path, guard, publish, log):
    """Single GPU. Guard before every forward; publish verified files, including stops."""
    guard()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one GPU")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rules = setup.frozen()
    panel = inputs.prepare(root)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)

    def write(name, obj):
        with (dest / name).open("x") as out:
            json.dump(obj, out, sort_keys=True, allow_nan=False)
        publish(name)

    # Verify every input identity before producing an output. No optimizer state on GPU.
    models = {name: inputs.restore(weights, name, panel) for name in order()}
    log("restored", len(models), "endpoints")
    runs = []
    refs = {}
    for case in cohort("validation"):
        guard()
        run = panel.load(root, case)
        runs.append(run)
        refs[case.sid] = baseline(root, run, rules)
        log("baseline verified", len(runs))
    write("baseline.json", refs)
    results = {}
    for name in order():
        guard()
        model = models.pop(name).to("cuda")
        for run in runs:
            guard()
            key, item = trajectory(model, panel, run, dest, guard)
            if key in results:
                raise ValueError("Duplicate origin")
            results[key] = item
            publish(key)
            log(
                "replayed",
                len(results),
                name,
                item["steps"],
                item["failure"] or "complete",
                round(item["elapsed_s"], 3),
                "s",
            )
        del model
    guard()
    if tuple(results) != outputs()[1:-1]:
        raise ValueError("Incomplete replay panel")
    index = {
        "task": "E3-2-free-runs",
        "setup": digest(setup.FREEZE),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "trajectories": results,
    }
    write("index.json", index)
    return len(results)
