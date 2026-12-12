"""Expand temporal validation without changing the pilot data, weights, or model selection."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tokop.data.source import DATA, digest
from tokop.data.tokamark import audit, parity, prepared
from tokop.data.windows import disjoint
from tokop.metrics.scores import baseline, paired, score
from tokop.models.operator import ABLATIONS
from tokop.run import inputs, load_model, predict, record, save_json

# Match training budget and actuator protocol within a seed.
MODELS = ("cnn_lstm", "local", "fno", "attention", "fno-zero")
CONTRASTS = (
    ("attention", "local"),
    ("fno", "local"),
    ("attention", "cnn_lstm"),
    ("fno", "cnn_lstm"),
    ("local", "cnn_lstm"),
    ("fno", "fno-zero"),
    ("attention", "persistence"),
    ("fno", "persistence"),
    ("fno", "attention"),
    *(("fno", name) for name in ABLATIONS),
    ("smooth", "local"),
    ("dilated", "local"),
)


def added_windows(original, expanded):
    """Exclude entire checkpoint-selection shots, not just previously scored windows."""
    new = ~np.isin(expanded.shot_id, original.shot_id)
    if not new.any():
        raise ValueError("No new validation shots")
    repeated = expanded.take(~new)
    for key, values in vars(original).items():
        np.testing.assert_array_equal(getattr(repeated, key), values, err_msg=f"Changed pilot {key}")
    return new


def comparison(scores, contrasts=CONTRASTS):
    return {
        "nrmse": {key: float(np.mean(list(per_shot.values()))) for key, per_shot in scores.items()},
        "paired": {
            f"{a} minus {b}": paired(scores[a], scores[b])
            for a, b in contrasts
            if a in scores and b in scores
        },
    }


def frozen_models(runs, selection, stats, train_shots, *, seed=17, labels=MODELS):
    frozen = {}
    budget = None
    for label in labels:
        name, _, zero = label.partition("-")
        path = runs / f"{name}-{train_shots}-{seed}-benchmark_replay{'-zero' if zero else ''}"
        checkpoint = path / "best.pt"
        model, ckpt = load_model(checkpoint, "cpu")
        cfg = ckpt["config"].copy()
        if (
            ckpt["cohort"] != selection
            or ckpt["stats"] != stats
            or ckpt["seed"] != seed
            or ckpt["model"] != name
            or ckpt["train_shots"] != train_shots
            or cfg["protocol"] != "benchmark_replay"
            or cfg.pop("zero_actuators") != bool(zero)
        ):
            raise ValueError(f"Not a matching pilot checkpoint: {path}")
        if budget is not None and cfg != budget:
            raise ValueError("Cannot pair different training budgets")
        budget = cfg
        original = json.loads((path / "metrics.json").read_text())
        frozen[label] = (model, ckpt, original["per_shot"], digest(checkpoint))
    return frozen


def expand(runs, val_shots):
    original, stats, selection = prepared("val")
    pilot = json.loads((DATA / "manifest.json").read_text())
    train_count = len(pilot["train"])
    if not len(pilot["val"]) < val_shots <= 100:
        raise ValueError("Choose a larger validation prefix, up to 100 shots")
    models = frozen_models(runs, selection, stats, train_count)
    out = Path(f"artifacts/rescore-{val_shots}")
    data = out / "data"
    audit(train_count, val_shots, 50, destination=data)
    val, _, cohort = prepared("val", source=data)
    if cohort["train_sha256"] != selection["train_sha256"] or len(set(val.shot_id)) != val_shots:
        raise ValueError("Training data changed or validation coverage incomplete")
    disjoint(pilot["train"], val.shot_id)
    score_expansion(original, val, selection, cohort, stats, models, out)


def score_expansion(original, val, selection, cohort, stats, models, out):
    added = added_windows(original, val)
    fresh = val.take(added)
    observed = added & val.profile_x_mask.any((1, 2))
    observed_val = val.take(observed)
    summary = {
        "selection": selection,
        "evaluation": cohort,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "selection_shots": np.unique(original.shot_id).tolist(),
        "added_shots": np.unique(fresh.shot_id).tolist(),
        "added_parity": parity(fresh),
        "observed_added_windows": int(observed.sum()),
        "observed_added_shots": len(set(observed_val.shot_id)),
        "checkpoints": {},
    }
    all_scores, fresh_scores, observed_scores = {}, {}, {}
    fresh_ids = set(map(str, fresh.shot_id))
    for label in ("persistence", "mean", *models):
        details = {}
        if label in models:
            model, ckpt, prior, sha = models[label]
            cfg = ckpt["config"]
            tensors = inputs(val, stats, cfg)
            start = perf_counter()
            pred = predict(model, tensors, stats, cfg["batch_size"], "cpu")
            details = {
                "inference_seconds": perf_counter() - start,
                "epoch": ckpt["epoch"],
                "seed": ckpt["seed"],
                "protocol": cfg["protocol"],
                "zero_actuators": cfg["zero_actuators"],
                "checkpoint_sha256": sha,
                "selection_val_sha256": selection["val_sha256"],
            }
            summary["checkpoints"][label] = details
        else:
            pred = baseline(val, stats, label)
        result = record(out / label, val, pred, stats, cohort, label, **details)
        shots = all_scores[label] = result["per_shot"]
        fresh_scores[label] = {k: v for k, v in shots.items() if k in fresh_ids}
        if label in models:
            if set(prior) != shots.keys() - fresh_ids:
                raise ValueError("Original evaluation shot IDs changed")
            np.testing.assert_allclose(
                [shots[s] for s in prior], list(prior.values()), atol=1e-6, rtol=0
            )
        observed_scores[label] = score(observed_val, pred[observed], stats, official=True)["per_shot"]
    summary.update(
        all=comparison(all_scores),
        added=comparison(fresh_scores),
        observed_added=comparison(observed_scores),
    )
    save_json(
        out / "per_shot.json",
        {"all": all_scores, "added": fresh_scores, "observed_added": observed_scores},
    )
    save_json(out / "summary.json", summary)
    for group in ("all", "added", "observed_added"):
        result = summary[group]
        print(group, result["nrmse"])
        for key, diff in result["paired"].items():
            print(f"  {key}: {diff['delta']:+.5f} {diff['ci95']}")
