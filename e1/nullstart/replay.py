"""E4b. Matched null histories from G0; a separate E3-compatible continuation control."""

import gc
import json
from pathlib import Path

import numpy as np
import torch

from forecast import big, training
from forecast.data import GRID
from forecast.exports import cohort, digest, verify_file
from forecast.fit import artifacts as training_artifacts
from freerun import inputs, runner, setup, startup, startup_metrics

from .fit import PLAN, POLICY

ORIGINAL = "faft-zero-xl-400k"
NEW = "faft-zero-xl-400k-nullstart"
COLD = ("original", "trained")
WARM = "warm"


def artifacts(plan=PLAN, *, through=None):
    yield from training_artifacts(plan, through=through)
    if through is not None and through != PLAN.updates:
        return
    for case in cohort("validation"):
        for view in (*COLD, WARM, "metrics"):
            yield f"{view}/{case.sid}.npz"
    yield "comparison.json"


def initial(state, slots=4):
    """One standardized dynamic frame, not an empty physical plasma."""
    if state.ndim != 4 or state.dtype != torch.float32 or not torch.isfinite(state).all():
        raise ValueError("Invalid frame zero")
    if slots not in (4, 8):
        raise ValueError("Unexpected history length")
    history = state.new_zeros((slots, *state.shape))
    history[-1].copy_(state)
    return history


def evolve(model, history, geo, controls, steps, guard):
    """Continue beyond the E3B 1000-step bound without a reset or another observation."""
    if not 1 <= steps <= 1100:
        raise ValueError("Unexpected archive length")
    a, reason = startup.evolve(model, history, geo, controls, min(steps, startup.LIMIT), guard)
    if reason or len(a) == steps:
        return a, reason
    generated = torch.from_numpy(a[-len(history) :]).to(history.device)
    b, reason = startup.evolve(model, generated, geo, controls, steps - len(a), guard)
    return np.concatenate((a, b)), reason


def cold(model, run, panel, view, guard):
    if view not in COLD or model.endpoint[0] != (ORIGINAL if view == "original" else NEW):
        raise ValueError("Unmatched model")
    if run.marker_sha256 != panel.validation[cohort("validation").index(run.case)]:
        raise ValueError("Validation identity changed")
    startup.support(run.frame, run.time_s, run.revision)
    if not np.array_equal(run.frame, np.arange(len(run.frame))):
        raise ValueError("Missing native frame")
    device = next(model.parameters()).device
    scale = panel.scales
    frame = torch.from_numpy(scale.fields.apply(run.fields[0], 0)).to(device)
    geo = torch.from_numpy(scale.geometry.apply(run.geometry, 0)).to(device)
    controls = torch.from_numpy(scale.controls.apply(run.controls, 0)).to(device)
    z, failure = evolve(model, initial(frame), geo, controls, len(run.frame) - 1, guard)
    sl = slice(1, len(z) + 1)
    return {
        "sid": run.case.sid,
        "marker": run.marker_sha256,
        "checkpoint": model.endpoint[0],
        "sha256": model.endpoint[1],
        "start": view,
        "history": np.array([-1, -1, -1, 0]),
        "origin": 0,
        "origin_s": run.time_s[0],
        "frame": run.frame[sl],
        "time_s": run.time_s[sl],
        "revision": run.revision[sl],
        "standardized": z,
        "failure": failure,
        "failed_lead": len(z) if failure else 0,
    }


def restore_new(dest, revision, panel):
    path = dest / "recover/100000.pt"
    fingerprint = digest(path)
    score = json.loads((dest / "scores/100000.json").read_bytes())
    if score["checkpoint_sha256"] != fingerprint or score["curve"]["examples"] != 400000:
        raise ValueError("Not the 400k endpoint")
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = big.build("xl")
    cfg = state["identity"]["settings"]
    expected = training.contract(model, panel.scales, revision=revision, settings=cfg)
    if (
        state["step"] != PLAN.updates
        or state["identity"] != expected
        or cfg["startup"] != POLICY
        or tuple(cfg["validation_markers"]) != panel.validation
        or (cfg["batch"], cfg["seed"], cfg["horizon"]) != (4, 17, 1)
    ):
        raise ValueError("Changed new-fit contract")
    model.load_state_dict(state["model"], strict=True)
    if not all(torch.isfinite(v).all() for v in model.parameters()):
        raise ValueError("Invalid checkpoint")
    model.endpoint = NEW, fingerprint
    return model.eval()


def add_profile(out, label, values, geo, *, history=False):
    for key, x in startup_metrics.profile(values, geo, history=history).items():
        out[f"{label}_{key}"] = x


def analyze(run, geo, records, panel, limits):
    scale = panel.scales.fields
    metrics = startup_metrics.reference_data(run, len(run.frame) - 1, geo, {"initial": (0,)}, scale)
    # Prefix-free A and B are the E3B common-age pair. The tail windows exactly match E3.
    for key, sl in [
        ("tail_A", slice(-200, -100)),
        ("tail_B", slice(-100, None)),
        ("four", slice(-104, -100)),
    ]:
        add_profile(metrics, key, run.fields[sl], geo, history=key == "four")
    summary = {}
    for label, rec in records.items():
        n = len(rec["frame"])
        failed = rec["failure"]
        if label in COLD:
            info = startup_metrics.evaluate(rec, metrics, geo, scale, limits)
        else:
            info = {
                "first": int(rec["origin"]) + 1,
                "last": int(rec["frame"][-1]) - int(bool(failed)),
                "failure": failed,
                "steps": n,
                "failed_lead": rec["failed_lead"],
            }
        if not failed:
            if not np.array_equal(rec["frame"][-100:], run.frame[-100:]):
                raise ValueError("Unmatched final window")
            x = (
                rec["standardized"][-100:] * scale.std[:, None, None, None]
                + scale.mean[:, None, None, None]
            )
            add_profile(metrics, "tail_" + label, x, geo)
        summary[label] = info
    return summary, metrics


def launch(root: Path, weights: Path, dest: Path, revision, publish, guard):
    guard()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU")
    gc.collect()
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    limits = setup.frozen()
    panel = inputs.prepare(root)
    verify_file(weights / (ORIGINAL + ".pt"), inputs.endpoints()[ORIGINAL])
    models = {
        "original": inputs.restore(weights, ORIGINAL, panel).cuda(),
        "trained": restore_new(dest, revision, panel).cuda(),
    }
    index = {
        "experiment": "E4b",
        "revision": revision,
        "models": {k: v.endpoint for k, v in models.items()},
        "runs": {},
    }
    for case in cohort("validation"):
        guard()
        run = panel.load(root, case)
        with np.load(root / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            geo = {k: g[k] for k in ("x", "y", "z", "bmag", "b_i", "jacobgeo")}
        records = {}
        for view in (*COLD, WARM):
            if view == WARM:
                rec = runner.replay(models["trained"], panel, run, guard)
            else:
                rec = cold(models[view], run, panel, view, guard)
            if rec["standardized"].shape[1:] != (9, *GRID):
                raise ValueError("Changed field support")
            records[view] = rec
            path = dest / view / (case.sid + ".npz")
            runner.save(path, rec)
            publish(path)
        summary, metrics = analyze(run, geo, records, panel, limits)
        index["runs"][case.sid] = summary
        path = dest / "metrics" / (case.sid + ".npz")
        runner.save(path, metrics)
        publish(path)
        print("E4b paired validation", case.sid, summary, flush=True)
        del run, records, metrics, rec
    path = dest / "comparison.json"
    with path.open("x") as f:
        json.dump(index, f, sort_keys=True, allow_nan=False)
    publish(path)
