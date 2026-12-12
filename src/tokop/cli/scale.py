"""Matched CPU runs. Only the original 16 shots select epochs; score the expansion afterwards."""

import json
from pathlib import Path

import numpy as np
import yaml
from filelock import FileLock

from tokop.cli.rescore import added_windows, comparison, frozen_models, score_expansion
from tokop.data.tokamark import audit, prepared
from tokop.data.windows import disjoint
from tokop.run import fit, save_json

SEEDS = (17, 18, 19)
MODELS = ("cnn_lstm", "fno", "attention", "local")


def average_seeds(replicates):
    """Average within each shot before bootstrapping. Report seed variation separately."""
    first = replicates[0]
    for replica in replicates[1:]:
        if replica.keys() != first.keys() or any(replica[m].keys() != first[m].keys() for m in first):
            raise ValueError("Mixed shots or models across seeds")
    means = {}
    scores = {}
    for model, shots in first.items():
        values = np.array([[replica[model][sid] for sid in shots] for replica in replicates])
        means[model] = dict(zip(shots, values.mean(0).tolist(), strict=True))
        scores[model] = values.mean(1).tolist()
    return {**comparison(means), "nrmse_by_seed": scores}


def train_once(out, train, val, selection, stats, config, seed, name):
    marker = out / "complete.json"
    params = {"seed": seed, "model": name, "cohort": selection, "config": config}
    if marker.exists():
        if json.loads(marker.read_text()) != params:
            raise ValueError(f"Different experiment under {out}")
        print(f"Already trained: {out}", flush=True)
        return
    print(f"Training {out}", flush=True)
    fit(train, val, stats, config, out, model_name=name, seed=seed, device="cpu", cohort=selection)
    save_json(marker, params)


def run_sweep(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "sweep.lock", timeout=0):
        run_locked(root)


def run_locked(root):
    original_train, _, _ = prepared("train")
    original_val, stats, pilot = prepared("val")
    if len(set(original_train.shot_id)) != 100 or len(set(original_val.shot_id)) != 16:
        raise ValueError("Keep the 100-train / 16-validation pilot as the active audit")
    data = root / "data"
    if not (data / "manifest.json").exists():
        audit(1000, 100, 50, destination=data)
    train, _, _ = prepared("train", source=data)
    val, _, cohort = prepared("val", source=data)
    if len(set(train.shot_id)) != 1000 or len(set(val.shot_id)) != 100:
        raise ValueError("Incomplete expanded cohort")
    disjoint(train.shot_id, val.shot_id)
    added_windows(original_train, train)
    added_windows(original_val, val)
    selection = {**cohort, "val_sha256": pilot["val_sha256"]}
    config = yaml.safe_load(Path("configs/cpu.yaml").read_text())
    fits = root / "fits"
    replicates = []
    for seed in SEEDS:
        for name in MODELS:
            out = fits / f"{name}-1000-{seed}-benchmark_replay"
            train_once(out, train, original_val, selection, stats, config, seed, name)
        models = frozen_models(fits, selection, stats, 1000, seed=seed, labels=MODELS)
        dest = root / f"seed-{seed}"
        score_expansion(original_val, val, selection, cohort, stats, models, dest)
        replicates.append(json.loads((dest / "per_shot.json").read_text()))
        summary = {group: average_seeds([r[group] for r in replicates]) for group in replicates[0]}
        save_json(root / "summary.json", {"seeds": SEEDS[: len(replicates)], **summary})
    print("CPU sweep complete", flush=True)
