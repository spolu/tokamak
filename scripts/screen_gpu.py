"""Profile, guard and run one frozen information screen. Never resume the reference campaigns."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import information as info
import numpy as np
import torch
from filelock import FileLock

from tokop.cli import campaign as c
from tokop.cli.budget import Budget, atomic_json
from tokop.data.full import REPORT, load_data
from tokop.data.source import digest
from tokop.data.windows import PROFILES, normalization
from tokop.metrics.campaign import profile_scores
from tokop.run import predict

BASE = Path("artifacts/runs/next")
AUDIT = Path("artifacts/next/06-inputs.json")
SOURCES = [
    Path("scripts/information.py"),
    Path("scripts/screen_gpu.py"),
    Path("uv.lock"),
    Path("configs/h100.yaml"),
    info.PLAN,
    Path("configs/pulses.yaml"),
    REPORT / "audit.json",
    AUDIT,
]
STAGES = ("actuator", "memory")


def software(stage):
    paths = [*sorted(Path("src/tokop").rglob("*.py")), *SOURCES]
    if stage == "memory":
        paths.append(info.AUDIT)
    return {str(p): digest(p) for p in paths}


def guard(stage, root):
    plan, configs = info.arms(stage)
    check = json.loads(AUDIT.read_text())
    if (
        check["script_sha256"] != digest(Path(info.__file__))
        or check["plan_sha256"] != digest(info.PLAN)
        or check["audit_sha256"] != digest(REPORT / "audit.json")
    ):
        raise ValueError("Wrong screen audit")
    spec = {
        "plan": plan,
        "stage": stage,
        "configs": configs,
        "software": software(stage),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "precision": "float32",
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
    path = root / "campaign.json"
    if path.exists():
        if not (root / "budget.json").is_file():
            raise ValueError("Missing prior accounting")
        if json.loads(path.read_text()) != spec:
            raise ValueError("Changed screen, environment or data; keep the old run")
    else:
        if any(p.name != "campaign.lock" for p in root.iterdir()):
            raise ValueError("Unidentified prior run")
        atomic_json(path, spec)
    return spec


def initialize(cfg, seed, device):
    torch.manual_seed(seed)
    model = info.build(cfg).to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])


def batches(train, stats, cfg, h, device):
    mean, std = normalization(stats, PROFILES)
    target = torch.as_tensor((train.target_y - mean) / std, dtype=torch.float32)
    return tuple(t.to(device) for t in (*info.prepare_inputs(train, stats, cfg, h), target))


def checkpoint_io(root, model, opt):
    """Time a durable checkpoint after AdamW state exists. Exclude no time from the ledger."""
    path = root / "profile.tmp"
    start = perf_counter()
    with path.open("wb") as handle:
        torch.save({"weights": model.state_dict(), "optimizer": opt.state_dict()}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    saved = perf_counter()
    size = path.stat().st_size
    state = torch.load(path, map_location="cpu", weights_only=True)
    elapsed = perf_counter() - saved
    if not state["optimizer"]["state"]:
        raise RuntimeError("Profiling an uninitialized optimizer")
    path.unlink()
    return {"write_s": saved - start, "read_s": elapsed, "bytes": size}


def profile(root, cfg, seed, batch, val_x, *, selection, audit, history, budget):
    torch.cuda.reset_peak_memory_stats()
    model, opt = initialize(cfg, seed, "cuda")
    n = len(batch[-1])
    size = cfg["batch_size"]
    if n < size:
        raise ValueError("Need a full batch")
    order = torch.randperm(n, device="cuda")
    elapsed = []
    for i in range(c.WARMUP + c.STEPS):
        budget.check()
        start_at = (i % (n // size)) * size
        torch.cuda.synchronize()
        start = perf_counter()
        loss = c.step(model, opt, batch, order[start_at : start_at + size], cfg)
        torch.cuda.synchronize()
        if not math.isfinite(loss):
            raise RuntimeError("Invalid probe update")
        if i >= c.WARMUP:
            elapsed.append(perf_counter() - start)
    start = perf_counter()
    score = c.selection_score(model, selection, val_x, audit, cfg, "cuda")
    val_time = perf_counter() - start
    if not math.isfinite(score):
        raise RuntimeError("Invalid probe evaluation")
    io = checkpoint_io(root, model, opt)
    info.invariant(
        selection.take(slice(0, size)),
        audit["stats"],
        cfg,
        history[:size] if history is not None else None,
        model=model,
        device="cuda",
    )
    p95 = float(np.quantile(elapsed, 0.95))
    epoch = (math.ceil(n / size) * p95 + val_time + max(1.0, 2 * io["write_s"])) * 1.15
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "steps": len(elapsed),
        "median_s": float(np.median(elapsed)),
        "p95_s": p95,
        "validation_s": val_time,
        "checkpoint": io,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "prediction_invariance_windows": size,
        "epoch_estimate_s": epoch,
        "report_estimate_s": 45
        + io["read_s"]
        + val_time * audit["report"]["val_windows"] / len(selection.t0),
    }


def fit(path, cfg, seed, batch, selection, val_x, audit, budget, device):
    """Same epoch order, optimizer, selection and stopping rule as campaign.train_fit."""
    path.mkdir(parents=True, exist_ok=True)
    model, opt = initialize(cfg, seed, device)
    curve, best, best_epoch = [], math.inf, 0
    latest = path / "latest.pt"
    meta = {
        "config": cfg,
        "seed": seed,
        "manifest_sha256": audit["manifest_sha256"],
        "stats": audit["stats"],
    }
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise ValueError("Wrong resume checkpoint")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        curve, best, best_epoch = state["curve"], state["best"], state["best_epoch"]
        del state
    while not c.finished(curve, best_epoch, cfg):
        start = perf_counter()
        epoch = len(curve) + 1
        gen = torch.Generator().manual_seed(seed * 1000 + epoch)
        order = torch.randperm(len(batch[-1]), generator=gen).to(device)
        model.train()
        losses = []
        for idx in order.split(cfg["batch_size"]):
            budget.check()
            losses.append(c.step(model, opt, batch, idx, cfg))
        val_start = perf_counter()
        budget.check()
        err = c.selection_score(model, selection, val_x, audit, cfg, device)
        if not math.isfinite(err) or not np.isfinite(losses).all():
            raise ValueError("Nonfinite training or selection")
        curve.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "selection_nrmse": err,
                "train_seconds": val_start - start,
                "selection_seconds": perf_counter() - val_start,
            }
        )
        if err < best:
            best, best_epoch = err, epoch
            c.checkpoint(path / "best.pt", {**meta, "epoch": epoch, "weights": model.state_dict()})
        c.checkpoint(
            latest,
            {
                "meta": meta,
                "curve": curve,
                "best": best,
                "best_epoch": best_epoch,
                "weights": model.state_dict(),
                "optimizer": opt.state_dict(),
            },
        )
        atomic_json(path / "curve.json", curve)
        print(path.name, curve[-1], flush=True)
    # A previous process may have stopped between the atomic latest and curve writes.
    atomic_json(path / "curve.json", curve)
    return best_epoch


def load_best(path, cfg, seed, audit, device):
    ck = torch.load(path / "best.pt", map_location=device, weights_only=True)
    if (
        ck["config"] != cfg
        or ck["seed"] != seed
        or ck["stats"] != audit["stats"]
        or ck["manifest_sha256"] != audit["manifest_sha256"]
    ):
        raise ValueError("Wrong fitted screen")
    curve = json.loads((path / "curve.json").read_text())
    best = min(curve, key=lambda row: row["selection_nrmse"])["epoch"]
    if not c.finished(curve, best, cfg) or ck["epoch"] != best:
        raise ValueError("Selection or stopping mismatch")
    model = info.build(cfg).to(device)
    model.load_state_dict(ck["weights"])
    return model, best


def evaluate(path, cfg, seed, audit, windows, h, budget, device):
    budget.check()
    model, epoch = load_best(path, cfg, seed, audit, device)
    stats = audit["stats"]
    size = cfg["batch_size"]
    check = windows["selection"].take(slice(0, size))
    hist = h["selection"]
    info.invariant(check, stats, cfg, None if hist is None else hist[:size], model=model, device=device)
    preds = []
    layout = []
    started = perf_counter()
    for name in ("report", "isolated", "sustained"):
        budget.check()
        w = windows[name]
        inputs = info.prepare_inputs(w, stats, cfg, h[name])
        pred = predict(model, inputs, stats, size, device)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite prediction")
        preds.append(pred)
        layout.append([name, len(pred)])
    elapsed = perf_counter() - started
    row = profile_scores(windows["report"], stats, audit["evaluator_std"], preds[0])
    # Store event predictions after report rows in the same hashed object. Score events offline.
    np.save(path / "pred.npy", np.concatenate(preds), allow_pickle=False)
    row.update(
        epoch=epoch,
        layout=layout,
        inference_seconds=elapsed,
        checked_windows=len(check.t0),
        checkpoint_sha256=digest(path / "best.pt"),
        prediction_sha256=digest(path / "pred.npy"),
        latest_sha256=digest(path / "latest.pt"),
        curve_sha256=digest(path / "curve.json"),
    )
    atomic_json(path / "scores.json", row)
    return row


def verified(path):
    row = json.loads((path / "scores.json").read_text())
    for name, tag in (
        ("pred.npy", "prediction"),
        ("best.pt", "checkpoint"),
        ("latest.pt", "latest"),
        ("curve.json", "curve"),
    ):
        if digest(path / name) != row[tag + "_sha256"]:
            raise ValueError(f"{path}: changed {name}")
    return row


def execute(root, spec, budget):
    budget.check()
    audit, train, selection, report, cases = load_data()
    windows = {
        "train": train,
        "selection": selection,
        "report": report,
        **{k: v[0] for k, v in cases.items()},
    }
    h = {k: info.load_history(k, w) if spec["stage"] == "memory" else None for k, w in windows.items()}
    plan, configs = spec["plan"], spec["configs"]
    params = json.loads(AUDIT.read_text())["parameters"]
    jobs = [(f"{name}-{s}", name, s) for s in plan["seeds"] for name in configs]
    print("Validated benchmark, events, histories and upstream persistence", flush=True)

    def data(cfg):
        return (
            batches(train, audit["stats"], cfg, h["train"], "cuda"),
            info.prepare_inputs(selection, audit["stats"], cfg, h["selection"]),
        )

    timings = {}
    for name, cfg in configs.items():
        budget.check()
        print("Profiling", name, flush=True)
        measured = profile(
            root,
            cfg,
            plan["seeds"][0],
            *data(cfg),
            selection=selection,
            audit=audit,
            history=h["selection"],
            budget=budget,
        )
        if measured["parameters"] != params[name]:
            raise RuntimeError("Changed architecture")
        timings[name] = measured
        print(name, measured, flush=True)
    estimates = {k: c.remaining(root / k, timings[name], configs[name]) for k, name, _ in jobs}
    print("Projected hours", sum(estimates.values()) / 3600, flush=True)
    atomic_json(root / "profile.json", {"profiles": timings, "projected_seconds": estimates})
    budget.approve(estimates)
    for key, name, seed in jobs:
        path = root / key
        if (path / "scores.json").exists():
            row = verified(path)
        else:
            budget.approve(estimates)
            budget.select(key)
            cfg = configs[name]
            batch, val_x = data(cfg)
            fit(path, cfg, seed, batch, selection, val_x, audit, budget, "cuda")
            del batch, val_x
            row = evaluate(path, cfg, seed, audit, windows, h, budget, "cuda")
            budget.select("setup")
        estimates[key] = 0
        print(key, "report NRMSE", row["report"]["nrmse"], flush=True)


def run(stage):
    if (
        stage not in STAGES
        or not torch.cuda.is_available()
        or "H100" not in torch.cuda.get_device_name()
    ):
        raise RuntimeError("Expected one authorized H100 screen")
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True
    root = BASE / stage / "campaign"
    root.mkdir(exist_ok=True, parents=True)
    with FileLock(root / "campaign.lock", timeout=0):
        spec = guard(stage, root)
        budget = Budget(root / "budget.json")
        try:
            execute(root, spec, budget)
        finally:
            budget.flush()
        print("Campaign complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    run(parser.parse_args().stage)
