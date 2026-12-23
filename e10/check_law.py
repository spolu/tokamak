"""Transfer the frozen pilot rule to unmodified Gkeyll data; no FAFT calls or fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import cohort
from freerun import inputs, setup

from .transport import SITES, WINDOW, cases, reduce_window

C = 0.5691
ISO = 0.2298
DC = 0.3511
NET = 0.0696


def blocks(run, geo):
    fields = run.fields[-WINDOW:]
    if len(fields) != WINDOW:
        raise ValueError("Need two complete reference windows")
    rows = [reduce_window(fields[j : j + 10], geo) for j in range(0, WINDOW, 10)]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def collect(root, group):
    setup.frozen()
    panel = inputs.prepare(root / "h1/receipts")
    rows = [blocks(r, g) for r, g in cases(root, panel, group)]
    if len(rows) != len(cohort(group)):
        raise ValueError("Missing runs")
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def stats(y, pred):
    """Rows are runs, columns are disjoint target blocks. Ratios normalize per run."""
    if y.ndim != 2 or y.shape != pred.shape or not np.isfinite([y, pred]).all():
        raise ValueError("Incomplete benchmark")
    dy = y - y.mean(1, keepdims=True)
    dp = pred - pred.mean(1, keepdims=True)
    error = abs(pred - y)
    scale = abs(y).mean(1)
    variance = (dy**2).sum(1)
    if np.any(scale <= 0) or np.any(variance <= 0):
        raise ValueError("Undefined score")
    return {
        "mae": float(error.mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "bias": float((pred - y).mean()),
        "sign": int((np.sign(y) == np.sign(pred)).sum()),
        "normalized_mae": float(np.mean(error.mean(1) / scale)),
        "within_skill": float(np.mean(1 - ((dp - dy) ** 2).sum(1) / variance)),
        "mae_by_run": error.mean(1).tolist(),
        "predicted_mean": float(pred.mean()),
    }


def score(rows, lead):
    if lead not in (0, 1):
        raise ValueError("Only now or one block ahead")
    end = rows["P"].shape[1] - lead
    past = {k: v[:, :end] for k, v in rows.items()}
    target = {k: v[:, lead:] for k, v in rows.items()}
    x = past["X"]
    zero = np.zeros_like(x)
    candidates = {
        "P": {
            "wave": C * x,
            "scalar": ISO * past["iso"],
            "signed": C * past["signed"],
            "dc": DC * x,
            "gradient": past["gradient"],
        },
        "Q": {"wave": NET * x},
        "par": {"opposed": C * x, "wave": (C + NET / 3) * x},
        "perp": {"opposed": -C * x, "wave": (-C + 2 * NET / 3) * x},
    }
    result = {}
    for key, predictions in candidates.items():
        predictions["zero"] = zero
        if lead:
            predictions["persistence"] = past[key]
        result[key] = {model: stats(target[key], v) for model, v in predictions.items()}
    return result


def calibration(p, x):
    """Descriptive only: 10 equal-count bins by frozen prediction across the full panel."""
    prediction = C * x.ravel()
    order = np.argsort(prediction).reshape(10, -1)
    return {
        "count": order.shape[1],
        "prediction": prediction[order].mean(1).tolist(),
        "target": p.ravel()[order].mean(1).tolist(),
        "target_p10_p90": np.quantile(p.ravel()[order], [0.1, 0.9], axis=1).tolist(),
    }


def summarize(data, group):
    runs = cohort(group)
    obj = {"order": [r.sid for r in runs], "sites": {}}
    for i, site in enumerate(SITES):
        row = {k: a[:, :, i] for k, a in data.items()}
        p, q, x = row["P"], row["Q"], row["X"]
        if p.shape != (len(runs), 20):
            raise ValueError("Wrong support")
        slopes = (p * x).sum(1) / (x**2).sum(1)
        obj["sites"][str(site)] = {
            "mean_by_run": {k: v.mean(1).tolist() for k, v in row.items()},
            "slope_by_run": slopes.tolist(),
            "calibration": calibration(p, x),
            "opposed": int((row["par"] * row["perp"] < 0).sum()),
            "expected_signs": int(((row["par"] > 0) & (row["perp"] < 0)).sum()),
            "negative_Q": int((q < 0).sum()),
            "negative_P": int((p < 0).sum()),
            "now": score(row, 0),
            "ahead": score(row, 1),
        }
    return obj


def main(root, out):
    result = {}
    for group in ("pilot", "validation"):
        result[group] = summarize(collect(root, group), group)
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
