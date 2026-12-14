"""One-device, resumable scaling sweep. No raw-data access, test split, or CPU training fallback."""

import json
import math
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from filelock import FileLock

from tokop.cli.budget import Budget, atomic_json
from tokop.data.full import REPORT, ROOT, load_data
from tokop.data.source import digest
from tokop.data.windows import PROFILES, normalization
from tokop.metrics.campaign import aggregate, profile_scores, pulse_scores
from tokop.metrics.scores import baseline, score
from tokop.run import build_model, inputs, load_model, predict, update

OUT = ROOT / "campaign"
WARMUP = 5
STEPS = 100


def settings(path):
    cfg = yaml.safe_load(path.read_text())
    train, models, seeds = cfg["training"], cfg["models"], cfg["seeds"]
    if (
        train["protocol"] != "benchmark_replay"
        or train["zero_actuators"]
        or not 0 < train["epochs"] <= 50
        or min(train["patience"], train["batch_size"]) < 1
        or not 0 < train["learning_rate"] < 1
        or train["clip_norm"] <= 0
    ):
        raise ValueError("Invalid replay training configuration")
    if not seeds or len(set(seeds)) != len(seeds) or not all(type(s) is int and s >= 0 for s in seeds):
        raise ValueError("Expected distinct integer seeds")
    if "replication" in cfg:
        plan = cfg["replication"]
        if not (0 < plan["target_train_hours"] < 12 and max(seeds) <= plan["last_seed"]):
            raise ValueError("Invalid replication plan")
    if models.get("local", {}).get("kind") != "local" or "persistence" in models:
        raise ValueError("Require local reference and reserve persistence for the baseline")
    for name, spec in models.items():
        if not name.isidentifier() or spec["kind"] not in ("local", "dilated", "fno"):
            raise ValueError("Invalid campaign model")
        if spec["kind"] == "fno" and not 1 <= spec["modes"] <= 69:
            raise ValueError("Invalid Fourier mode count")
    return cfg


def trial_config(cfg, name):
    arch = cfg["models"][name].copy()
    kind = arch.pop("kind")
    return kind, {**cfg["training"], "architecture": arch}


def initialize(kind, cfg, seed, device):
    torch.manual_seed(seed)
    model = build_model(kind, cfg["architecture"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    return model, opt


def tensors(w, stats, cfg, device):
    mean, std = normalization(stats, PROFILES)
    target = torch.as_tensor((w.target_y - mean) / std, dtype=torch.float32)
    return tuple(t.to(device) for t in (*inputs(w, stats, cfg), target))


def step(model, opt, batches, idx, cfg):
    *x, y = (t.index_select(0, idx) for t in batches)
    return update(model, opt, x, y, cfg["clip_norm"])


def selection_score(model, selection, features, audit, cfg, device):
    pred = predict(model, features, audit["stats"], cfg["batch_size"], device)
    return score(selection, pred, audit["stats"], evaluator_std=audit["evaluator_std"])["nrmse"]


def preflight(cfg, audit, train, selection):
    # Use training/selection data only. No fitted weights or expanded report scores written.
    batch = tensors(train.take(slice(0, 2)), audit["stats"], cfg["training"], "cpu")
    for name in cfg["models"]:
        kind, settings = trial_config(cfg, name)
        model, opt = initialize(kind, settings, cfg["seeds"][0], "cpu")
        loss = step(model, opt, batch, torch.arange(2), settings)
        pred = predict(
            model,
            inputs(selection.take(slice(0, 2)), audit["stats"], settings),
            audit["stats"],
            2,
            "cpu",
        )
        if not math.isfinite(loss) or not np.isfinite(pred).all():
            raise ValueError(f"Failed preflight: {name}")
        print(name, sum(p.numel() for p in model.parameters()), "parameters; CPU update + inference OK")


def profile(kind, cfg, seed, batches, selection, val_x, audit, budget):
    torch.cuda.reset_peak_memory_stats()
    model, opt = initialize(kind, cfg, seed, "cuda")
    n = len(batches[-1])
    size = cfg["batch_size"]
    if n < size:
        raise ValueError("Need a full batch for timing")
    times = []
    order = torch.randperm(n, device="cuda")
    for i in range(WARMUP + STEPS):
        budget.check()
        offset = (i % (n // size)) * size
        torch.cuda.synchronize()
        start = perf_counter()
        step(model, opt, batches, order[offset : offset + size], cfg)
        torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(perf_counter() - start)
    start = perf_counter()
    selection_score(model, selection, val_x, audit, cfg, "cuda")
    val_time = perf_counter() - start
    p95 = float(np.quantile(times, 0.95))
    # Assume no early stopping. Allow for epoch checkpoints, reporting and disk IO.
    epoch = (math.ceil(n / size) * p95 + val_time + 1) * 1.15
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "steps": len(times),
        "median_s": float(np.median(times)),
        "p95_s": p95,
        "validation_s": val_time,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "epoch_estimate_s": epoch,
        "report_estimate_s": 30 + val_time * audit["report"]["val_windows"] / len(selection.shot_id),
    }


def checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def finished(curve, best_epoch, cfg):
    return len(curve) >= cfg["epochs"] or len(curve) - best_epoch >= cfg["patience"]


def train_fit(path, kind, cfg, seed, batches, selection, val_x, audit, device, budget):
    path.mkdir(parents=True, exist_ok=True)
    model, opt = initialize(kind, cfg, seed, device)
    curve, best, best_epoch = [], math.inf, 0
    latest = path / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        curve, best, best_epoch = state["curve"], state["best"], state["best_epoch"]
        del state
    while not finished(curve, best_epoch, cfg):
        start = perf_counter()
        epoch = len(curve) + 1
        # Identical batches across architectures and after a resume, independent of model RNG.
        order = torch.randperm(
            len(batches[-1]), generator=torch.Generator().manual_seed(seed * 1000 + epoch)
        ).to(device)
        model.train()
        losses = []
        for idx in order.split(cfg["batch_size"]):
            budget.check()
            losses.append(step(model, opt, batches, idx, cfg))
        val_start = perf_counter()
        budget.check()
        err = selection_score(model, selection, val_x, audit, cfg, device)
        curve.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "selection_nrmse": err,
                "train_seconds": val_start - start,
                "selection_seconds": perf_counter() - val_start,
            }
        )
        if not math.isfinite(err):
            raise ValueError(f"Nonfinite selection score at epoch {epoch}")
        if err < best:
            best, best_epoch = err, epoch
            checkpoint(
                path / "best.pt",
                {
                    "weights": model.state_dict(),
                    "model": kind,
                    "config": cfg,
                    "seed": seed,
                    "stats": audit["stats"],
                    "epoch": epoch,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "train_shots": audit["train_shots"],
                    "train_windows": audit["train_windows"],
                    "cohort": {
                        "type": "mast",
                        "task": "task_3-1",
                        "split": "val",
                        "selection_ids": audit["selection_ids"],
                        "manifest_sha256": audit["manifest_sha256"],
                    },
                },
            )
        checkpoint(
            latest,
            {
                "curve": curve,
                "weights": model.state_dict(),
                "optimizer": opt.state_dict(),
                "best_epoch": best_epoch,
                "best": best,
            },
        )
        atomic_json(path / "curve.json", curve)
        print(path.name, curve[-1], flush=True)
    return best_epoch


def evaluate_fit(path, w, cases, audit, device, budget):
    budget.check()
    model, ckpt = load_model(path / "best.pt", device)
    cfg = ckpt["config"]
    batch = inputs(w, audit["stats"], cfg)
    start = perf_counter()
    pred = predict(model, batch, audit["stats"], cfg["batch_size"], device)
    elapsed = perf_counter() - start
    budget.check()
    metrics = profile_scores(w, audit["stats"], audit["evaluator_std"], pred)
    metrics.update(
        epoch=ckpt["epoch"],
        inference_seconds=elapsed,
        checkpoint_sha256=digest(path / "best.pt"),
        pulses=pulse_scores(cases, audit["stats"], cfg, device, model),
    )
    # Predictions align with report rows in the audited val.npz, with no duplicated labels.
    np.save(path / "pred.npy", pred, allow_pickle=False)
    metrics["prediction_sha256"] = digest(path / "pred.npy")
    atomic_json(path / "scores.json", metrics)
    return metrics


def remaining(path, profile, cfg):
    if (path / "scores.json").exists():
        return 0
    epochs = cfg["epochs"]
    if (path / "latest.pt").exists():
        state = torch.load(path / "latest.pt", weights_only=True, map_location="cpu")
        epochs = (
            0 if finished(state["curve"], state["best_epoch"], cfg) else epochs - len(state["curve"])
        )
    return epochs * profile["epoch_estimate_s"] + profile["report_estimate_s"]


def execute(args, cfg, budget, *, device="cuda"):
    audit, train, selection, evaluation, cases = load_data()
    stats = audit["stats"]
    train_cfg = cfg["training"]
    batches = tensors(train, stats, train_cfg, device)
    val_x = inputs(selection, stats, train_cfg)
    del train
    profiles, estimates = {}, {}
    for name in cfg["models"]:
        kind, trial = trial_config(cfg, name)
        measured = profile(kind, trial, cfg["seeds"][0], batches, selection, val_x, audit, budget)
        print("Profile", name, measured, flush=True)
        profiles[name] = measured
        for seed in cfg["seeds"]:
            key = f"{name}-{seed}"
            estimates[key] = remaining(OUT / key, measured, trial)
    print(f"Projected remaining: {sum(estimates.values()) / 3600:.2f} GPU-hours", flush=True)
    atomic_json(OUT / "profile.json", {"profiles": profiles, "projected_seconds": estimates})
    budget.approve(estimates)
    if args.profile:
        return
    persist = profile_scores(
        evaluation, stats, audit["evaluator_std"], baseline(evaluation, stats, "persistence")
    )
    persist["pulses"] = pulse_scores(cases, stats, train_cfg, device)
    atomic_json(OUT / "persistence.json", persist)
    by_seed, completed = [], []
    train_seconds = 0.0
    plan = cfg.get("replication", {})
    target = plan.get("target_train_hours", 0) * 3600
    last = max(cfg["seeds"])
    extra = range(last + 1, plan.get("last_seed", last) + 1)
    for seed in [*cfg["seeds"], *extra]:
        if seed in extra:
            # Decide solely from training time of complete rounds, never from report scores.
            if train_seconds >= target:
                break
            estimates = {
                f"{name}-{seed}": remaining(OUT / f"{name}-{seed}", profiles[name], train_cfg)
                for name in cfg["models"]
            }
            budget.approve(estimates)
            print(
                f"Additional matched round {seed}: {sum(estimates.values()):.0f}s projected", flush=True
            )
        rows = {"persistence": persist}
        for name in cfg["models"]:
            key = f"{name}-{seed}"
            path = OUT / key
            if (path / "scores.json").exists():
                row = json.loads((path / "scores.json").read_text())
                if (
                    digest(path / "best.pt") != row["checkpoint_sha256"]
                    or digest(path / "pred.npy") != row["prediction_sha256"]
                ):
                    raise ValueError(f"Changed completed fit {key}")
            else:
                budget.approve(estimates)
                budget.select(key)
                kind, trial = trial_config(cfg, name)
                train_fit(path, kind, trial, seed, batches, selection, val_x, audit, device, budget)
                row = evaluate_fit(path, evaluation, cases, audit, device, budget)
                budget.select("setup")
            estimates[key] = 0
            rows[name] = row
            curve = json.loads((path / "curve.json").read_text())
            train_seconds += sum(epoch["train_seconds"] for epoch in curve)
            print(key, "report NRMSE", row["report"]["nrmse"], flush=True)
        by_seed.append(rows)
        completed.append(seed)
        summary = aggregate(by_seed, list(cfg["models"]))
        atomic_json(
            OUT / "summary.json", {"seeds": completed, "train_seconds": train_seconds, **summary}
        )
        print(f"Finished {len(completed)} rounds; {train_seconds / 3600:.3f} training hours", flush=True)
        print("Report NRMSE", summary["report"]["nrmse"], flush=True)
    if train_seconds < target:
        raise RuntimeError("Training target not reached within configured seed limit")
    print("Campaign complete", flush=True)


def run(args):
    cfg = settings(args.config)
    if args.check:
        audit, train, selection, _, cases = load_data()
        print(
            "Verified",
            audit["train_windows"],
            "train windows;",
            audit["report"]["val_windows"],
            "report;",
            {k: len(w.shot_id) for k, (w, _) in cases.items()},
            "report events",
        )
        preflight(cfg, audit, train, selection)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device; use campaign --check for offline CPU preflight")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    # Select a kernel before the first fixed-shape Conv1d; the H100 heuristic is slow.
    torch.backends.cudnn.benchmark = True
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / "campaign.lock", timeout=0):
        revision = sha256()
        for p in sorted(Path("src/tokop").rglob("*.py")):
            revision.update(p.read_bytes())
        metadata = {
            "config": cfg,
            "audit_sha256": digest(REPORT / "audit.json"),
            "source_sha256": revision.hexdigest(),
            "uv_lock_sha256": digest(Path("uv.lock")),
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "precision": "float32",
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        }
        path = OUT / "campaign.json"
        if path.exists() and json.loads(path.read_text()) != metadata:
            raise ValueError(
                "Different campaign, data, hardware or code. Preserve and move the old campaign first."
            )
        atomic_json(path, metadata)
        budget = Budget(OUT / "budget.json")
        try:
            budget.check()
            execute(args, cfg, budget)
        finally:
            budget.flush()
