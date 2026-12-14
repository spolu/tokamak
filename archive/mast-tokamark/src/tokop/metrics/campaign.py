"""Frozen report partition only. Keep an individual shot as the unit across all seeds."""

import numpy as np
import yaml

from tokop.cli.scale import average_seeds
from tokop.metrics.pulses import RULES, band, compare, outcomes
from tokop.metrics.scores import baseline, error_breakdown, paired, score
from tokop.run import inputs, predict


def profile_scores(w, stats, scales, pred):
    present = w.profile_x_mask.any((1, 2))
    return {
        "report": score(w, pred, stats, evaluator_std=scales),
        "observed": score(w.take(present), pred[present], stats, evaluator_std=scales),
        "slices": error_breakdown(w, pred, baseline(w, stats, "persistence")),
    }


def pulse_scores(cases, stats, cfg, device, model=None):
    rules = yaml.safe_load(RULES.read_text())
    result = {}
    for kind, (w, history) in cases.items():
        coords = w.channel_coords[0]
        if model is None:
            pred = baseline(w, stats, "persistence")
        else:
            pred = predict(model, inputs(w, stats, cfg), stats, cfg["batch_size"], device)
        truth = band(w.target_y[..., 0], coords, rules)
        projected = band(np.where(w.target_mask[..., 0], pred[..., 0], np.nan), coords, rules)
        rows = result[kind] = {}
        for sd in (rules["threshold_sd"], *rules["sensitivity_sd"]):
            target = outcomes(truth, history, sd, rules)
            forecast = outcomes(projected, history, sd, rules)
            row = compare(target, forecast, rules["min_shots"])
            # Never score a miss or false alarm as a timing error of zero.
            row["arrival_errors_ms"] = {
                str(sid): 5 * abs(int(a) - int(b))
                for sid, a, b in zip(w.shot_id, target[0], forecast[0], strict=True)
                if a >= 0 and b >= 0
            }
            row["peak_errors_eV"] = dict(
                zip(map(str, w.shot_id), abs(target[1] - forecast[1]).tolist(), strict=True)
            )
            rows[f"{sd}sd"] = row
    return result


def pulse_comparisons(by_seed, names):
    """Use exactly the same shots for both models and every seed, not conditional MAEs."""
    minimum = yaml.safe_load(RULES.read_text())["min_shots"]
    result = {}
    for kind, levels in by_seed[0]["local"]["pulses"].items():
        result[kind] = {}
        for level in levels:
            contrasts = result[kind][level] = {}
            for name in names:
                if name == "local":
                    continue
                entry = contrasts[f"{name} minus local"] = {}
                for key in ("arrival_errors_ms", "peak_errors_eV"):
                    groups = [
                        [seed[m]["pulses"][kind][level][key] for seed in by_seed]
                        for m in (name, "local")
                    ]
                    common = sorted(set.intersection(*(set(g) for group in groups for g in group)))
                    if len(common) < minimum:
                        entry[key] = {"n_shots": len(common), "status": "insufficient_cohort"}
                    else:
                        means = [
                            {sid: float(np.mean([g[sid] for g in group])) for sid in common}
                            for group in groups
                        ]
                        entry[key] = paired(*means)
    return result


def aggregate(by_seed, names):
    contrasts = [(name, ref) for name in names for ref in ("local", "persistence") if name != ref]
    contrasts += [
        (a, b)
        for a, b in (("fno24", "fno12"), ("wide24", "fno24"), ("wide48", "wide24"), ("xl48", "wide48"))
        if a in names and b in names
    ]
    results = {}
    for key in ("report", "observed"):
        shots = [{name: metrics[key]["per_shot"] for name, metrics in rows.items()} for rows in by_seed]
        results[key] = average_seeds(shots, contrasts)
    results["pulses"] = pulse_comparisons(by_seed, names)
    return results
