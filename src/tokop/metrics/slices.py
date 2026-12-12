"""Exploratory paired RMSE by diagnostic region, lead and realized NBI on added shots."""

import argparse
import json
from pathlib import Path

import numpy as np

from tokop.data.tokamark import prepared
from tokop.data.windows import CONTROLS, PROFILES
from tokop.metrics.diagnostics import load_predictions
from tokop.metrics.scores import paired
from tokop.run import save_json


def groups(w):
    # Masks broadcast to [window, lead, channel, signal]. The two branches are diagnostic locations.
    yield "overall", True
    yield "change", w.profile_x_mask[:, None]
    for i in range(10):
        yield f"lead_{5 * (i + 1)}ms", (np.arange(10) == i)[None, :, None, None]
    for i in range(3):
        yield f"channels_{40 * i}_{40 * i + 39}", (np.arange(120) // 40 == i)[None, None, :, None]
    nbi = w.actuator_x[:, 20:, CONTROLS.index("summary-power_nbi")]
    complete = np.isfinite(nbi).all(1)
    high = nbi.mean(1) >= 1e5
    yield "nbi_below_100kW", (complete & ~high)[:, None, None, None]
    yield "nbi_at_least_100kW", (complete & high)[:, None, None, None]


def shot_rmse(error_sq, valid, shot_ids):
    # Each valid measurement counts once within a shot; final means weight shots equally.
    shots, index = np.unique(shot_ids, return_inverse=True)
    count = np.bincount(index, valid.sum((1, 2)))
    total = np.bincount(index, np.where(valid, error_sq, 0).sum((1, 2)))
    keep = count > 0
    return dict(zip(map(str, shots[keep]), np.sqrt(total[keep] / count[keep]).tolist(), strict=True))


def analyze(runs, data):
    val, _, cohort = prepared("val", source=data)
    summary = json.loads((runs / "summary.json").read_text())
    if summary["evaluation"] != cohort:
        raise ValueError("Wrong audit for predictions")
    added = np.isin(val.shot_id, summary["added_shots"])
    w = val.take(added)
    errors = {}
    for key in ("local", "attention", "fno", "persistence"):
        pred = load_predictions(runs / key, val)[added]
        if not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions for {key}")
        errors[key] = (pred - w.target_y) ** 2
    result = {}
    for group, mask in groups(w):
        # Change error equals profile error restricted to paired origin/target observations.
        valid = w.target_mask & mask
        result[group] = {}
        for j, signal in enumerate(PROFILES):
            scores = {k: shot_rmse(e[..., j], valid[..., j], w.shot_id) for k, e in errors.items()}
            rows = {"shots": len(scores["local"]), "valid": int(valid[..., j].sum())}
            if rows["shots"]:
                rows["rmse"] = {k: float(np.mean(list(v.values()))) for k, v in scores.items()}
                for name in ("attention", "fno"):
                    diff = paired(scores[name], scores["local"])
                    rows[f"{name} minus local"] = {k: diff[k] for k in ("delta", "ci95")}
            result[group][signal] = rows
    save_json(runs / "slices.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/rescore-100"))
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    analyze(args.runs, args.data or args.runs / "data")
