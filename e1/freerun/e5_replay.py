"""E5 terminal checkpoints: uninterrupted FP32 cold and warm runs, never training inputs."""

import json

import numpy as np
import torch
from e0 import reference

from forecast import exports, fit
from forecast.e5_inputs import require
from nullstart import replay

from . import diagnostics, hole, inputs, rules, runner, score, startup, startup_metrics

WINDOWS = ("age", "tail", "warm")


def cold(model, run, panel, guard):
    startup.support(run.frame, run.time_s, run.revision)
    device = next(model.parameters()).device
    scales = panel.scales
    geo = torch.from_numpy(scales.geometry.apply(run.geometry, 0)).to(device)
    ctrl = torch.from_numpy(scales.controls.apply(run.controls, 0)).to(device)
    first = torch.from_numpy(scales.fields.apply(run.fields[0], 0)).to(device)
    slots = getattr(model, "history", inputs.HISTORY)
    z, reason = replay.evolve(
        model, replay.initial(first, slots), geo, ctrl, len(run.frame) - 1, guard
    )
    sl = slice(1, len(z) + 1)
    return {
        "sid": run.case.sid,
        "marker": run.marker_sha256,
        "checkpoint": model.endpoint[0],
        "sha256": model.endpoint[1],
        "start": "cold",
        "history": np.array([-1] * (slots - 1) + [0]),
        "origin": 0,
        "origin_s": run.time_s[0],
        "frame": run.frame[sl],
        "time_s": run.time_s[sl],
        "revision": run.revision[sl],
        "standardized": z,
        "failure": reason,
        "failed_lead": len(z) if reason else 0,
    }


def warm(model, run, panel, guard):
    """Keep the original E3 warm path for C4 and the same 100 target frames for C8."""
    if model.history == inputs.HISTORY:
        return runner.replay(model, panel, run, guard)
    index = exports.cohort("validation").index(run.case)
    require(model.history == 8 and panel.validation[index] == run.marker_sha256, "Warm inputs")
    start = inputs.origin(run.frame, run.time_s, run.revision)
    device = next(model.parameters()).device
    require(device.type != "cuda" or not torch.backends.cuda.matmul.allow_tf32, "Disable TF32")
    scales = panel.scales
    geo = torch.from_numpy(scales.geometry.apply(run.geometry, 0)).to(device)
    ctrl = torch.from_numpy(scales.controls.apply(run.controls, 0)).to(device)
    x = run.fields[start + 1 - model.history : start + 1]
    obs = torch.from_numpy(scales.fields.apply(x, 1)).to(device)
    with torch.autocast(device.type, enabled=False):
        z, reason = startup.evolve(model, obs, geo, ctrl, inputs.STEPS, guard)
    sl = slice(start + 1, start + 1 + len(z))
    return {
        "sid": run.case.sid,
        "marker": run.marker_sha256,
        "checkpoint": model.endpoint[0],
        "sha256": model.endpoint[1],
        "origin": run.frame[start],
        "origin_s": run.time_s[start],
        "frame": run.frame[sl],
        "time_s": run.time_s[sl],
        "standardized": z,
        "failure": reason,
        "failed_lead": len(z) if reason else 0,
    }


def analyze(run, geo, records, scale, limits):
    truth = run.fields
    metrics = startup_metrics.reference_data(run, len(run.frame) - 1, geo, {"initial": (0,)}, scale)
    info = startup_metrics.evaluate(records["cold"], metrics, geo, scale, limits)
    result = {"sid": run.case.sid, "cold": info, "windows": {}}
    ix, iz = reference.midplane(geo["x"], geo["z"])
    base = score.baseline(run, geo, limits)
    result["reference"] = base["pair"]
    for window in WINDOWS:
        warm = window == "warm"
        rec = records["warm" if warm else "cold"]
        start = 400 if window == "age" else len(truth) - 100
        x = rec["standardized"]
        n = len(x) - int(bool(rec["failure"]))
        offset = start - int(rec["origin"]) - 1
        require(
            offset >= 0
            and np.array_equal(
                rec["frame"], np.arange(rec["origin"] + 1, rec["origin"] + len(x) + 1)
            ),
            "Replay clock",
        )
        count = max(0, min(100, n - offset))
        shot = (
            x[offset : offset + count] * scale.std[:, None, None, None]
            + scale.mean[:, None, None, None]
        )
        failed = "" if count == 100 else rec["failure"] or "incomplete_window"
        a, b = truth[start - 100 : start], truth[start : start + 100]
        slots = len(records["cold"]["history"])
        held = truth[start - slots : start] if warm else truth[:1]
        entry = {
            "start": start,
            "failure": failed,
            "steps": count,
            "validity": None,
            "hole": {
                "A": hole.measure(a, geo),
                "B": hole.measure(b, geo),
                "I": hole.measure(held, geo, baseline=True),
                "C": hole.measure(shot, geo, failure=failed),
            },
        }
        for name, fields in (("A", a), ("B", b), ("I", held), ("C", shot)):
            if name == "C" and failed:
                continue
            replay.add_profile(metrics, window + "_" + name, fields, geo, history=name == "I")
        if count:
            entry["validity"] = diagnostics.validity(shot, ix, iz)
        if warm:
            entry["horizon"] = (
                diagnostics.horizon(truth[start - 1], b[:count], shot, scale.std) if count else None
            )
            if count == 100 and not any(entry["validity"]["plane_counts"][:2]):
                try:
                    entry["pair"] = diagnostics.compare(
                        diagnostics.plane(shot, geo), base["target"], limits["thresholds"]
                    )
                except FloatingPointError:
                    entry["diagnostic_failure"] = "nonfinite_diagnostic"
        result["windows"][window] = entry
    return result, metrics


def evaluate(model, root, dest, scales, valid_markers, limits, rank, world, guard):
    panel = inputs.Panel(scales, valid_markers, {})
    cases = exports.cohort("validation")
    results = []
    for i in range(rank, len(cases), world):
        guard()
        case = cases[i]
        run = panel.load(root, case)
        records, overlap = {}, {}
        for mode, predict in (("cold", cold), ("warm", warm)):
            if not hasattr(model, "overlap_disagreement"):
                records[mode] = predict(model, run, panel, guard)
                continue
            samples = []

            def observe(module, args, decoded, samples=samples):
                samples.append(model.overlap_disagreement(module, args, decoded.detach()))

            with model.decoder.register_forward_hook(observe):
                records[mode] = predict(model, run, panel, guard)
            values = torch.cat(samples).cpu().numpy()
            require(values.shape == (len(records[mode]["frame"]), 9, 32), "Overlap coverage")
            overlap[f"overlap_{mode}_rms"] = values
        for name, rec in records.items():
            runner.save(dest / name / (case.sid + ".npz"), rec)
        with np.load(root / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            result, metrics = analyze(run, dict(g), records, scales.fields, limits)
        metrics.update(overlap)
        if getattr(model, "stripe_diagnostics", False):
            from .stripe import diagnostic

            result["stripe"], extra = diagnostic(run.fields, records, scales.fields)
            metrics.update(extra)
        result["checkpoint_sha256"] = model.endpoint[1]
        runner.save(dest / "metrics" / (case.sid + ".npz"), metrics)
        path = dest / "physics" / (case.sid + ".json")
        fit.write_json(path, result)
        results.append({"sid": case.sid, "digest": exports.digest(path)})
        print(
            "replayed",
            model.endpoint[0],
            case.sid,
            len(records["cold"]["frame"]),
            len(records["warm"]["frame"]),
            flush=True,
        )
    return results


def summary(dest, reports, reset, persistence, limits):
    outcomes = {}
    holes = {k: {} for k in WINDOWS}
    for report in reports:
        sid = report["sid"]
        path = dest / "physics" / (sid + ".json")
        require(exports.digest(path) == report["digest"], "Replay digest")
        info = json.loads(path.read_bytes())
        require(info["sid"] == sid, "Replay identity")
        for window in WINDOWS:
            holes[window][sid] = info["windows"][window]["hole"]
        warm = info["windows"]["warm"]
        failures = [warm["failure"]] if warm["failure"] else []
        if not failures:
            v = warm["validity"]
            if np.any(np.asarray(v["fraction"]) > limits["grid_fraction_limit"]):
                failures.append("grid")
            if np.any(np.asarray(v["plane_counts"]) > limits["plane_count_limit"]):
                failures.append("midplane")
            if not warm.get("pair"):
                failures.append(warm.get("diagnostic_failure", "undefined_density_ratio"))
        outcomes[sid] = {"failures": failures, "pair": warm.get("pair")}
    return {
        "reports": reports,
        "holes": {k: hole.summarize(v) for k, v in holes.items()},
        "warm_failures": {k: v["failures"] for k, v in outcomes.items()},
        "warm_screen": rules.assess(outcomes, limits, reset=reset, persistence=persistence),
    }
