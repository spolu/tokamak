"""Reduce fixed B2.H11 substitutions to public, run-balanced error tables."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import data, exports

from . import c8
from . import c8_formulas as laws
from . import c8_head_report as prior
from . import c8_heads as hd
from . import c8_stencil as st
from . import c8_study as study
from .c8 import require

FIELDS = (*data.FIELDS, "all")


def load(folder, group):
    is_one = group == "replacement"
    positions = st.ORIGINS if is_one else (99,)
    rules = laws.RULES if is_one else study.FEEDBACK
    meta = json.loads((folder / group / "done.json").read_bytes())
    require(
        meta["fit"] == exports.digest(folder / "pilot/done.json")
        and meta["group_type"] == group
        and tuple(meta["rules"]) == rules,
        "Wrong fit or interventions",
    )
    rows = [r for _, _, r in hd.records(folder / group, "heads", positions)]
    n = len(exports.cohort("validation"))
    return {
        k: np.stack([r[k] for r in rows]).reshape(n, len(positions), *rows[0][k].shape)
        for k in rows[0]
    }


def recovery(error):
    """Rows are simulations. Column zero removes the head's full history message."""
    require((error[:, 0] > 0).all(), "Null intervention")
    return 1 - error / error[:, :1]


def describe(key, series):
    require(series.shape == (16,) and np.isfinite(series).all(), "Missing cases")
    return {
        key: float(np.median(series)),
        key + "_lo": float(np.min(series)),
        key + "_hi": float(np.max(series)),
    }


def substitutions(rec):
    head = recovery(rec["messages"].mean(1))
    corr = recovery(prior.joint(rec["correction"].mean(1)))
    forecast = prior.joint(rec["forecast"].mean(1))
    excess = forecast[:, 1:] / forecast[:, :1] - 1
    table = []
    fields = []
    for i, name in enumerate(laws.RULES):
        metrics = {
            "rule": name,
            **describe("message", head[:, i]),
            **describe("density", corr[:, i, 0]),
            **describe("joint", corr[:, i, -1]),
            **describe("density_mse", excess[:, i, 0]),
            **describe("joint_mse", excess[:, i, -1]),
        }
        good = (
            (head[:, i] >= 0.9)
            & (corr[:, i, 0] >= 0.9)
            & (corr[:, i, -1] >= 0.9)
            & (excess[:, i, 0] <= 0.05)
        )
        metrics["runs_meeting_cut"] = int(good.sum())
        metrics["meets_medians"] = int(
            min(metrics[k] for k in ("message", "density", "joint")) >= 0.90
            and metrics["density_mse"] <= 0.05
        )
        table.append(metrics)
        for j, field in enumerate(FIELDS):
            fields.append(
                {
                    "rule": name,
                    "field": field,
                    **describe("recovery", corr[:, i, j]),
                    **describe("mse_change", excess[:, i, j]),
                    "below_intact": int((excess[:, i, j] < 0).sum()),
                    "mean_mse": float(forecast[:, i + 1, j].mean()),
                    "intact_mean_mse": float(forecast[:, 0, j].mean()),
                }
            )
    density = recovery(rec["density"].mean(1))
    scalar = [
        {
            "rule": key,
            **describe("recovery", density[:, i]),
            "positive": int((density[:, i] > 0).sum()),
        }
        for i, key in enumerate(laws.DENSITY, 1)
    ]
    return table, fields, scalar


def feedback(rec):
    forecast = prior.joint(rec["truth"][:, 0])
    corr = recovery(prior.joint(rec["difference"][:, 0]))
    require(rec["replay"].max() < 5e-5, "Warm replay")
    rows = []
    for j, key in enumerate(study.FEEDBACK[1:]):
        for lead in range(4):
            for i, field in enumerate(FIELDS):
                truth = forecast[:, 0, lead, i]
                y = forecast[:, j + 1, lead, i]
                excess = y / truth - 1
                rows.append(
                    {
                        "rule": key,
                        "us": 2 * (lead + 1),
                        "field": field,
                        **describe("recovery", corr[:, j, lead, i]),
                        **describe("mse_change", excess),
                        "below_intact": int((excess < 0).sum()),
                        "mean_mse": float(y.mean()),
                        "intact_mean_mse": float(truth.mean()),
                    }
                )
    return rows


def pilot_scores(stats, params):
    result = {}
    for name, group in (("latent", laws.LATENT), ("density", laws.DENSITY)):
        g = stats[name]
        for k, ids in group.items():
            b = params[k]
            result[k] = float((2 * b @ g[list(ids), -1] - b @ g[np.ix_(ids, ids)] @ b) / g[-1, -1])
    return result


def summarize(folder):
    params, stats = study.read_fit(folder / "pilot")
    one, free = (load(folder, g) for g in ("replacement", "feedback"))
    old = prior.panel(folder.parent / "heads/heads")
    np.testing.assert_allclose(free["warm_self"][:, 0], old["edited"][:, 1, st.HEAD], rtol=2e-4)
    np.testing.assert_allclose(free["truth"][:, 0, 0, 0], old["mse"][:, 1], rtol=2e-4)
    table, fields, density = substitutions(one)
    rollout = feedback(free)
    w = one["attention"].mean(axis=(0, 1))
    np.testing.assert_allclose(w.sum(), 1, atol=1e-12)
    std = np.sqrt(one["attention_sq"].mean(axis=(0, 1)) - w**2)
    terms = one["lag_energy"].sum(1) / one["messages"][:, :, 0].sum(1)[:, None]
    info = {
        "checkpoint": c8.CHECKPOINT,
        "validation_origins": st.ORIGINS,
        "pilot_origins": hd.POSITIONS,
        "validation_runs": len(exports.cohort("validation")),
        "pilot_runs": len(exports.cohort("pilot")),
        "head": hd.NAMES[st.HEAD],
        "weights_validation": w.tolist(),
        "weight_std": std.tolist(),
        "term_energy_ratio_median": np.median(terms, axis=0).tolist(),
        "scalar_coefficients": {
            k: params[k].tolist() for k in ("mean", *laws.LATENT, *laws.DENSITY)
        },
        "pilot_recovery": pilot_scores(stats, params),
        "max_direct_rms": float(max(stats["direct"].max(), one["direct"].max())),
        "max_replay_rms": float(free["replay"].max()),
        "max_reconstruction_relative_norm": float(
            max(one["reconstruction"].max(), stats["reconstruction"].max())
        ),
    }
    return info, {"replacements": table, "fields": fields, "density": density, "feedback": rollout}


def main(folder, out):
    info, tables = summarize(folder)
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        prior.dump(out, key, rows)
    with (out / "summary.json").open("x") as f:
        json.dump(info, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
