"""One admitted M-1 fit at a time. Never schedule work from this module."""

import math
import os
from time import perf_counter

import m_profile as p
import numpy as np
import torch

from tokop.cli.budget import atomic_json
from tokop.cli.campaign import finished
from tokop.data.source import digest
from tokop.data.windows import PROFILES, normalization
from tokop.metrics.campaign import profile_scores

OUTPUTS = {
    "best.pt": "checkpoint",
    "latest.pt": "latest",
    "pred.npy": "prediction",
    "curve.json": "curve",
    "panel.pt": "auxiliary",
}


def selected(curve, cfg):
    if not curve or len(curve) > cfg["epochs"]:
        raise ValueError("Invalid training length")
    best = 0
    for i, row in enumerate(curve, 1):
        if row["epoch"] != i or not math.isfinite(row["selection_nrmse"]):
            raise ValueError("Invalid selection curve")
        if not best or row["selection_nrmse"] < curve[best - 1]["selection_nrmse"]:
            best = i
        if finished(curve[:i], best, cfg) and i != len(curve):
            raise ValueError("Training continued after stopping")
    return best


def training(path, meta, audit, windows, data, obj, budget, device):
    name, seed, cfg = meta["name"], meta["seed"], meta["training"]
    path.mkdir(exist_ok=True, parents=True)
    model, opt = p.initialize(name, seed, device)
    latest = path / "latest.pt"
    curve = []
    best = 0
    best_state = None
    if latest.exists():
        row = torch.load(latest, map_location="cpu", weights_only=True)
        if row["meta"] != meta or selected(row["curve"], cfg) != row["best_epoch"]:
            raise ValueError("Resume mismatch")
        model.load_state_dict(row["weights"])
        opt.load_state_dict(row["optimizer"])
        curve, best, best_state = row["curve"], row["best_epoch"], row["best_weights"]
        del row
    elif (path / "best.pt").exists() or (path / "curve.json").exists():
        raise ValueError("Missing resume state")
    n = len(data["train"])
    while not finished(curve, best, cfg):
        budget.check()
        start = perf_counter()
        epoch = len(curve) + 1
        order, panel = p.epoch_inputs(n, seed, epoch, device)
        losses = []
        for idx in order.split(p.BATCH):
            parts, _ = p.smoke.step(
                model, opt, data["train"], idx, panel, obj, micro=cfg["microbatch"], limit=budget
            )
            losses.append(parts)
        del panel, order
        terms = torch.stack(losses).mean(0).cpu().tolist()
        val = perf_counter()
        err = p.selection_score(model, windows, data, audit, cfg["microbatch"], budget)
        if not all(map(math.isfinite, [err, *terms])):
            raise ValueError("Nonfinite loss or selection score")
        curve.append(
            {
                "epoch": epoch,
                "terms": terms,
                "updates": len(losses),
                "selection_nrmse": err,
                "train_seconds": val - start,
                "selection_seconds": perf_counter() - val,
            }
        )
        if not best or err < curve[best - 1]["selection_nrmse"]:
            best = epoch
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        # Keep best weights inside the atomic resume file, even across a crash between writes.
        p.durable(
            latest,
            {
                "meta": meta,
                "weights": model.state_dict(),
                "optimizer": opt.state_dict(),
                "curve": curve,
                "best_epoch": best,
                "best_weights": best_state,
            },
        )
        atomic_json(path / "curve.json", curve)
        print(path.name, curve[-1], flush=True)
    atomic_json(path / "curve.json", curve)
    p.durable(path / "best.pt", {"meta": meta, "weights": best_state, "epoch": best})
    return best


def load_best(path, meta, device):
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    curve = p.b.read(path / "curve.json")
    cfg = meta["training"]
    epoch = selected(curve, cfg)
    if state["meta"] != meta or state["epoch"] != epoch or not finished(curve, epoch, cfg):
        raise ValueError("Invalid best state")
    model, _ = p.initialize(meta["name"], meta["seed"], device)
    model.load_state_dict(state["weights"])
    return model.eval(), epoch


@torch.no_grad()
def report_pass(model, inputs, seed, size, budget):
    """Clean field codes; separately, predicted values only where known readings were evicted."""
    n = len(inputs.profiles)
    panel = p.evictions(n, seed, 0, inputs.profiles.device)
    out, fields, observations, signals = [], [], [], []
    for start in range(0, n, size):
        budget.check()
        ix = slice(start, start + size)
        x, m = inputs.take(ix), panel.take(ix)
        clean = model(*x)
        out.append(clean.forecast.cpu())
        fields.append(clean.equilibrium.cpu())
        del clean
        corrupt = model(*x.apply(m))
        observations.append(corrupt.profiles[m.profiles & x.profiles.isfinite()].cpu())
        signals.append(corrupt.sensors[m.sensors & x.sensors.isfinite()].cpu())
    saved = {
        "field_codes": torch.cat(fields),
        "profiles": torch.cat(observations),
        "sensors": torch.cat(signals),
        "profile_mask": panel.profiles.cpu(),
        "sensor_mask": panel.sensors.cpu(),
    }
    if not all(torch.isfinite(saved[k]).all() for k in ("field_codes", "profiles", "sensors")):
        raise ValueError("Nonfinite reconstruction")
    return torch.cat(out).numpy(), saved


def evaluate(path, meta, audit, windows, data, budget, device):
    model, epoch = load_best(path, meta, device)
    size = meta["training"]["microbatch"]
    check = data["selection"].inputs.take(slice(0, min(size, 32)))
    p.smoke.invariants(model, check)
    score = p.selection_score(model, windows, data, audit, size, budget)
    expected = p.b.read(path / "curve.json")[epoch - 1]["selection_nrmse"]
    if not math.isclose(score, expected, rel_tol=1e-6, abs_tol=1e-7):
        raise ValueError("Reloaded selection mismatch")
    start = perf_counter()
    scaled, saved = report_pass(model, data["report"].inputs, meta["seed"], size, budget)
    mean, std = normalization(audit["stats"], PROFILES)
    predictions = [scaled * std + mean]
    for split in ("isolated", "sustained"):
        predictions.append(p.predict(model, data[split].inputs, audit["stats"], size, budget))
    elapsed = perf_counter() - start
    layout = [
        [name, len(x)] for name, x in zip(("report", "isolated", "sustained"), predictions, strict=True)
    ]
    row = profile_scores(windows["report"], audit["stats"], audit["evaluator_std"], predictions[0])
    budget.check()
    p.durable(path / "panel.pt", saved)
    with (path / "pred.tmp").open("wb") as file:
        np.save(file, np.concatenate(predictions), allow_pickle=False)
        file.flush()
        os.fsync(file.fileno())
    (path / "pred.tmp").replace(path / "pred.npy")
    row.update(
        epoch=epoch,
        meta=meta,
        layout=layout,
        inference_and_panel_seconds=elapsed,
        checked_windows=len(check.profiles),
    )
    for file, key in OUTPUTS.items():
        row[key + "_sha256"] = digest(path / file)
    atomic_json(path / "scores.json", row)
    return row


def verified(path, meta):
    row = p.b.read(path / "scores.json")
    if row["meta"] != meta or any(
        digest(path / file) != row[key + "_sha256"] for file, key in OUTPUTS.items()
    ):
        raise ValueError("Changed fit artifacts")
    return row
