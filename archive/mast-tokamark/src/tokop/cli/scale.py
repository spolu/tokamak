"""Matched CPU runs. Only the original 16 shots select epochs; score the expansion afterwards."""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml
from filelock import FileLock

from tokop.cli.rescore import CONTRASTS, added_windows, comparison, frozen_models, score_expansion
from tokop.data.tokamark import audit, prepared
from tokop.data.windows import disjoint
from tokop.models.operator import ABLATIONS
from tokop.run import fit, save_json

SEEDS = (17, 18, 19)
MODELS = ("cnn_lstm", "fno", "attention", "local")


def average_seeds(replicates, contrasts=CONTRASTS):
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
    return {**comparison(means, contrasts), "nrmse_by_seed": scores}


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


@lru_cache(maxsize=1)
def training_data(root):
    # Load once per process. Never pickle the full training set or send expanded validation to workers.
    train, _, cohort = prepared("train", source=root / "data")
    val, stats, pilot = prepared("val")
    return train, val, stats, {**cohort, "val_sha256": pilot["val_sha256"]}


def init_worker(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def fit_job(root, selection, config, seed, name):
    key = f"{name}-1000-{seed}-benchmark_replay"
    with FileLock(root / "workers" / f"{key}.lock"):
        train, val, stats, actual = training_data(root)
        if selection != actual:
            raise ValueError("Worker data differs from validated cohort")
        train_once(root / "fits" / key, train, val, selection, stats, config, seed, name)


def trained_seeds(root, selection, config, jobs, models=MODELS):
    """Only the coordinator evaluates and writes summaries, in reproducible seed order."""
    if jobs == 1:
        for seed in SEEDS:
            for name in models:
                fit_job(root, selection, config, seed, name)
            yield seed
        return

    # Separate interpreters isolate torch.manual_seed and avoid forking threaded PyTorch.
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_worker,
        initargs=(torch.get_num_threads(),),
    ) as pool:
        # Schedule long fits first to avoid leaving one local model running alone at the end.
        tasks = [(seed, name) for name in reversed(models) for seed in SEEDS]
        if models == ABLATIONS:
            # Interleave costly local runs with cheaper spectral controls.
            tasks = [(seed, name) for seed in SEEDS for name in models]
        pending = {(s, m): pool.submit(fit_job, root, selection, config, s, m) for s, m in tasks}
        for seed in SEEDS:
            for name in models:
                pending[seed, name].result()
            yield seed


def run_sweep(root: Path, *, jobs=1, ablations=False):
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "sweep.lock", timeout=0):
        run_locked(root, jobs, ablations)


def run_locked(root, jobs, ablations=False):
    training_data.cache_clear()
    original_train, _, _ = prepared("train")
    pilot_val, _, _ = prepared("val")
    if len(set(original_train.shot_id)) != 100 or len(set(pilot_val.shot_id)) != 16:
        raise ValueError("Keep the 100-train / 16-validation pilot as the active audit")
    data = root / "data"
    if not (data / "manifest.json").exists():
        audit(1000, 100, 50, destination=data)
    train, original_val, stats, selection = training_data(root)
    val, _, cohort = prepared("val", source=data)
    if len(set(train.shot_id)) != 1000 or len(set(val.shot_id)) != 100:
        raise ValueError("Incomplete expanded cohort")
    disjoint(train.shot_id, val.shot_id)
    added_windows(original_train, train)
    added_windows(original_val, val)
    config = yaml.safe_load(Path("configs/cpu.yaml").read_text())
    fits = root / "fits"
    output = root / "ablations" if ablations else root
    tasks = ABLATIONS if ablations else MODELS
    labels = (*ABLATIONS, "local", "fno") if ablations else MODELS
    if ablations:
        for seed in SEEDS:
            references = frozen_models(fits, selection, stats, 1000, seed=seed, labels=("local", "fno"))
            if any(ckpt["config"] != config for _, ckpt, _, _ in references.values()):
                raise ValueError("Ablations must use the original training budget")
    replicates = []
    print(f"CPU sweep: {jobs} fit worker(s), {torch.get_num_threads()} torch threads each", flush=True)
    for seed in trained_seeds(root, selection, config, jobs, tasks):
        models = frozen_models(fits, selection, stats, 1000, seed=seed, labels=labels)
        dest = output / f"seed-{seed}"
        score_expansion(original_val, val, selection, cohort, stats, models, dest)
        replicates.append(json.loads((dest / "per_shot.json").read_text()))
        summary = {group: average_seeds([r[group] for r in replicates]) for group in replicates[0]}
        save_json(output / "summary.json", {"seeds": SEEDS[: len(replicates)], **summary})
    print("CPU sweep complete", flush=True)
