"""Paired validation comparisons. Never merge cohorts, training seeds or protocols."""

import json
from pathlib import Path

from tokop.metrics.diagnostics import diagnostics
from tokop.metrics.scores import paired
from tokop.run import save_json


def summarize(runs: Path):
    metrics = {p.parent.name: json.loads(p.read_text()) for p in sorted(runs.glob("*/metrics.json"))}
    if not metrics:
        raise ValueError(f"No metrics under {runs}")
    val_ids = {m["cohort"]["val_sha256"] for m in metrics.values()}
    if len(val_ids) != 1:
        raise ValueError("Mixed validation windows. Use a separate runs directory per cohort.")
    rows = [
        "# MAST temporal validation subset",
        "",
        "| run | NRMSE | Δ vs persistence [95%] | parameters | best epoch | fit s |",
        "| :-- | --: | --: | --: | --: | --: |",
    ]
    fits = {}
    for key, m in metrics.items():
        path = runs / key / "training.json"
        n, epoch, elapsed = "-", "-", "-"
        if path.exists():
            fit = fits[key] = json.loads(path.read_text())
            n, epoch = fit["parameters"], fit["best_epoch"]
            elapsed = round(fit["resources"]["fit_seconds"], 1)
        delta = m["vs_persistence"]
        lo, hi = delta["ci95"]
        rows.append(
            f"| {key} | {m['nrmse']:.5f} | {delta['delta']:+.5f} [{lo:+.5f}, {hi:+.5f}] "
            f"| {n} | {epoch} | {elapsed} |"
        )

    rows += [
        "",
        "## Paired shot bootstrap (10,000 resamples)",
        "",
        "Differences below zero favor the first model. Same budget, seed, protocol and windows.",
        "",
    ]
    comparisons = {}
    for key, fit in fits.items():
        for other, ref in fits.items():
            if key == other or any(fit[k] != ref[k] for k in ("seed", "cohort", "train_shots")):
                continue
            cfg, other_cfg = fit["config"].copy(), ref["config"].copy()
            zero, other_zero = cfg.pop("zero_actuators"), other_cfg.pop("zero_actuators")
            if cfg != other_cfg or zero:
                continue
            if other_zero:
                if fit["model"] != ref["model"]:
                    continue
            elif ref["model"] not in ("local", "cnn_lstm") or fit["model"] == "cnn_lstm":
                continue
            contrast = f"{key} minus {other}"
            result = paired(metrics[key]["per_shot"], metrics[other]["per_shot"])
            comparisons[contrast] = result
            lo, hi = result["ci95"]
            rows.append(f"- {contrast}: {result['delta']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    diagnostics(runs, metrics)
    save_json(runs / "paired.json", comparisons)
    save_json(runs / "resources.json", {k: v["resources"] for k, v in fits.items()})
    save_json(runs / "metrics.json", metrics)
    output = "\n".join(rows) + "\n"
    (runs / "summary.md").write_text(output)
    print(output)
