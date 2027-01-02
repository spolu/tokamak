"""Frozen M222 ensembles. One isolated device, no training or collective operations."""

import hashlib
import json
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import m_patch
from forecast import (
    e5_inputs,
    e5_panel,
    e5_repeat,
    e5_run,
    exports,
    fit,
    metrics,
    startup,
    training,
)
from forecast.e5_inputs import require
from freerun import e5_replay, inputs, runner, stripe

MEMBERS = {"A": "m222", "D": "mo-d", "F": "mf-f", "I": "mf-i"}
GROUPS = ("AD", "FD", "AFID")
RUNS = tuple(f"{method}-{group}" for method in ("weights", "stepwise") for group in GROUPS)
STEP = 400_000


def endpoint(run, pin) -> str:
    require(run in RUNS, "Unknown ensemble")
    group = run.split("-")[1]
    digests = [pin["members"][letter]["sha256"] for letter in group]
    return hashlib.sha256(json.dumps([run, digests]).encode()).hexdigest()


class Stepwise(torch.nn.Module):
    """The caller advances one shared history with the FP32 mean, never member histories."""

    history = inputs.HISTORY
    patch = m_patch.PATCHES["m222"]
    stripe_diagnostics = True

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)

    def forward(self, history, geometry, controls):
        predictions = [net(history, geometry, controls).float() for net in self.members]
        return torch.stack(predictions).mean(0)


@torch.no_grad()
def _weights(members):
    model = deepcopy(members[0])
    params = [dict(net.named_parameters()) for net in members]
    for key, target in model.named_parameters():
        target.copy_(torch.stack([p[key] for p in params]).mean(0))
    return model


def _member(folder, name, pin, scales, proofs):
    path = folder / "400000.pt"
    meta = folder / "identity.json"
    require(
        name == pin["run"]
        and exports.digest(meta) == pin["identity"]
        and exports.digest(path) == pin["sha256"],
        "Member pin mismatch",
    )
    identity = json.loads(meta.read_bytes())
    cfg = identity["settings"]
    model = m_patch.build("m222")
    contract = training.contract(model, scales, revision=pin["revision"], settings=cfg)
    require(
        json.loads(json.dumps(contract)) == identity
        and cfg["run"] == name
        and cfg["history"] == model.history == 4
        and cfg["patch"] == list(model.patch)
        and cfg["token_grid"] == list(model.tokens)
        and cfg["batch"] == 8
        and cfg["horizon"] == 1
        and cfg["bf16"] is True
        and cfg["deterministic"] == e5_repeat.policy()
        and cfg["train_ids"] == [c.sid for c in e5_panel.training()]
        and len(cfg["validation_markers"]) == len(exports.cohort("validation"))
        and set(cfg["proofs"]) == {*proofs, "draws.json"}
        and all(cfg["proofs"][k] == v for k, v in proofs.items()),
        "M222 contract or panel mismatch",
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state["run"] == name
        and state["step"] == state["scheduler"]["last_epoch"] == cfg["updates"] == STEP
        and state["world"] == len(state["states"]) == cfg["world"] == len(cfg["devices"])
        and json.loads(json.dumps(state["identity"])) == identity,
        "Wrong terminal checkpoint",
    )
    model.load_state_dict(state["model"], strict=True)
    require(
        all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in state["model"].values()),
        "Invalid member parameters",
    )
    # draws.json covers a different roster per job. Compare the actual terminal stream.
    lane = {"run", "world", "devices", "objective", "overlap_policy", "fghi_policy", "proofs"}
    common = {k: v for k, v in cfg.items() if k not in lane}
    return model.eval(), (common, state["draw_sha256"], state["sampler"])


def restore(root: Path, pin: dict, device: torch.device, guard: Callable) -> tuple:
    guard()
    if device.type == "cuda":
        require(torch.cuda.device_count() == 1 and device.index in (None, 0), "Isolate one GPU")
        e5_repeat.configure()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    panel = root / "panel"
    proofs = {
        k: exports.digest(panel / Path(k).name)
        for k in ("cache/scales.json", "cache/persistence.json", "calibration.json")
    }
    scales = e5_inputs.restore_scales(json.loads((panel / "scales.json").read_bytes()))
    limits = json.loads((panel / "calibration.json").read_bytes())
    require(len(scales.markers) == e5_panel.TRAIN, "Training panel")
    members = {}
    for letter, name in MEMBERS.items():
        guard()
        net, contract = _member(
            root / "members" / letter, name, pin["members"][letter], scales, proofs
        )
        buffers = dict(net.named_buffers())
        if not members:
            reference, constants = contract, buffers
        require(
            contract == reference
            and buffers.keys() == constants.keys()
            and all(torch.equal(v, constants[k]) for k, v in buffers.items()),
            "Member settings, training stream or constants differ",
        )
        members[letter] = net
    models = {}
    for run in RUNS:
        guard()
        method, group = run.split("-")
        nets = [members[k] for k in group]
        model = _weights(nets) if method == "weights" else Stepwise(deepcopy(nets))
        model.endpoint = run, endpoint(run, pin)
        model.validation_markers = tuple(reference[0]["validation_markers"])
        models[run] = model.to(device).eval()
    return models, scales, limits


def _conditioning(run, scales, device):
    geo = torch.from_numpy(scales.geometry.apply(run.geometry, 0)).to(device)
    ctrl = torch.from_numpy(scales.controls.apply(run.controls, 0)).to(device)
    return geo, ctrl


@torch.no_grad()
def probe(models, root, scales, rank, guard):
    guard()
    require(type(rank) is int and rank in range(8) and set(models) == set(RUNS), "Probe layout")
    cases = exports.cohort("validation")[rank::8]
    first = models[RUNS[0]]
    device = next(first.parameters()).device
    panel = inputs.Panel(scales, first.validation_markers, {})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seconds = dict.fromkeys(RUNS, 0.0)
    for case in cases:
        guard()
        run = panel.load(root, case)
        geo, ctrl = _conditioning(run, scales, device)
        end = len(run.frame) - inputs.STEPS
        hist = torch.from_numpy(scales.fields.apply(run.fields[end - inputs.HISTORY : end], 1))
        args = hist[None].to(device), geo[None], ctrl[None]
        for name, model in models.items():
            require(not model.training and model.endpoint[0] == name, "Probe endpoint")
            for bf16 in (False, True):
                guard()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    a = model(*args)
                    require(torch.isfinite(a).all() and a.shape == hist[0:1].shape, "Bad probe")
                    guard()
                    start = time.perf_counter()
                    b = model(*args)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    elapsed = time.perf_counter() - start
                    require(torch.equal(a, b), "Nondeterministic probe")
                    if not bf16:
                        require(a.dtype == torch.float32, "FP32 probe")
                        seconds[name] += elapsed / len(cases)
        del run
    return {
        "seconds_per_step": seconds,
        "peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "cases": [c.sid for c in cases],
        "deterministic_finite": ["fp32", "bf16"],
    }


@torch.no_grad()
def _scores(model, run, scales, guard):
    """Recreate E5 batches without a packed cache. Never reduce a partial horizon."""
    device = next(model.parameters()).device
    geo, ctrl = _conditioning(run, scales, device)
    (size,) = startup.lengths([run.frame])
    require(size >= startup.SUPPORT + 4, "Missing validation support")
    frames = torch.empty(run.fields.shape, device=device, dtype=torch.float32)
    for j in range(0, size, 16):
        guard()
        block = scales.fields.apply(run.fields[j : j + 16].astype("f8"), 1)
        frames[j : j + len(block)].copy_(torch.from_numpy(block))

    def score(horizon):
        n = size - startup.SUPPORT - horizon + 1
        total = torch.zeros(horizon, 9, device=device, dtype=torch.float64)
        preds = []
        offsets = torch.arange(-model.history, horizon, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            for j in range(0, n, 8):
                targets = startup.SUPPORT + torch.arange(j, min(j + 8, n), device=device)
                x = frames[targets[:, None] + offsets]
                hist, truth = x[:, : model.history].contiguous(), x[:, model.history :]
                g = geo.expand(len(targets), *geo.shape).contiguous()
                c = ctrl.expand(len(targets), *ctrl.shape).contiguous()
                for lead in range(horizon):
                    guard()
                    pred = model(hist, g, c).float()
                    if not torch.isfinite(pred).all():
                        return None
                    if horizon == 1:
                        preds.append(pred)
                    else:
                        total[lead] += (
                            (pred.double() - truth[:, lead]).square().mean((2, 3, 4)).sum(0)
                        )
                    if lead + 1 < horizon:
                        hist = torch.cat((hist[:, 1:], pred[:, None]), 1)
        row = {"sid": run.case.sid, "origins": n}
        if horizon == 1:
            # Full reset uses native FP64-standardized truth, not the rounded H4 targets.
            s = metrics.score_run(
                run, scales, predictions=torch.cat(preds).cpu().numpy(), history=startup.SUPPORT
            )
            require(s.targets == n, "Reset support")
            row.update(errors=[s.mse.tolist()], details=asdict(s))
        else:
            row["errors"] = (total / n).cpu().tolist()
        return e5_run.collect([row], [size], horizon, True)["by_run"][0]

    result = {"sid": run.case.sid, "sha256": model.endpoint[1]}
    failures = []
    for name, horizon in (("validation", 1), ("four", 4)):
        result[name] = score(horizon)
        if result[name] is None:
            failures.append(f"H{horizon}: nonfinite prediction")
    result["failure"] = "; ".join(failures)
    return result


def evaluate_case(model, root, dest, scales, limits, case, guard):
    guard()
    require(not model.training and model.endpoint[0] in RUNS, "Expected frozen ensemble")
    panel = inputs.Panel(scales, model.validation_markers, {})
    run = panel.load(root, case)
    records = {}
    for mode, predict in (("cold", e5_replay.cold), ("warm", e5_replay.warm)):
        records[mode] = predict(model, run, panel, guard)
        guard()
        runner.save(dest / mode / f"{case.sid}.npz", records[mode])
    guard()
    with np.load(root / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
        result, values = e5_replay.analyze(run, dict(g), records, scales.fields, limits)
    result["stripe"], extra = stripe.diagnostic(run.fields, records, scales.fields)
    values.update(extra)
    result["checkpoint_sha256"] = model.endpoint[1]
    guard()
    runner.save(dest / "metrics" / f"{case.sid}.npz", values)
    guard()
    fit.write_json(dest / "physics" / f"{case.sid}.json", result)
    del records, values, extra
    scores = _scores(model, run, scales, guard)
    guard()
    fit.write_json(dest / "scores" / f"{case.sid}.json", scores)
