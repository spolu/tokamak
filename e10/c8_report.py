"""Reduce E10 C8 probes to run-balanced summaries; no weights or field arrays are emitted."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import data, exports

from . import c8, c8_control, probe


def describe(values, reference=None):
    a = np.asarray(values, dtype=float)
    c8.require(a.ndim == 1 and np.isfinite(a).all(), "Expected finite per-run values")
    out = {"median": float(np.median(a)), "min": float(a.min()), "max": float(a.max())}
    if reference is not None:
        out["above"] = int((a > reference).sum())
    return out


def load(folder, group):
    ids = [c.sid for c in exports.cohort(group)]
    origins = c8.ORIGINS if group == "validation" else (99,)
    info = json.loads((folder / "done.json").read_bytes())
    c8.require(info["group"] == group and info["checkpoint"] == c8.CHECKPOINT, "Checkpoint")
    names = [f"{s}-{t}.npz" for s in ids for t in origins]
    c8.require(set(info["files"]) == set(names), "Incomplete panel")
    parts, checks = [], []
    for name in names:
        path = folder / name
        c8.require(exports.digest(path) == info["files"][name], "Changed evidence")
        with np.load(path, allow_pickle=False) as rec:
            row = dict(rec)
        center = name.endswith("-99.npz")
        c8.require(
            ("replay_diff" in row) == (group == "validation" and center), "Missing replay check"
        )
        if group == "validation" and center:
            checks.append({k: row.pop(k) for k in ("difference_5", "common_5")})
        row.pop("replay_diff", None)
        parts.append(row)
    stacked = {
        k: np.stack([r[k] for r in parts]).reshape(len(ids), len(origins), *parts[0][k].shape)
        for k in parts[0]
    }
    if checks:
        stacked.update({k: np.stack([r[k] for r in checks]) for k in checks[0]})
    return info, stacked


def summarize(panel):
    # Average squared errors over the same origins within run before taking ratios.
    raw = {k[4:]: v.mean(axis=1) for k, v in panel.items() if k.startswith("mse_")}
    error = {}
    for name, scores in raw.items():
        ratio = scores / raw["full"]
        error[name] = {
            "mean_mse": float(scores.mean()),
            "ratio": describe(scores.mean(axis=1) / raw["full"].mean(axis=1), 1),
            "by_field": {k: describe(ratio[:, i], 1) for i, k in enumerate(data.FIELDS)},
        }
    charge = {}
    for pct in (5, 10) if "difference_5" in panel else (10,):
        a, b = [panel[f"{k}_{pct}"] for k in ("difference", "common")]
        if pct == 10:
            a, b = a.mean(axis=1), b.mean(axis=1)
        ratios = np.sqrt(a / b)
        charge[str(pct)] = {k: describe(ratios[:, i], 1) for i, k in enumerate(data.FIELDS)}
    if "difference_5" in panel:
        center = c8.ORIGINS.index(99)
        for k in ("difference", "common"):
            charge[k + "_linearity"] = describe(
                np.sqrt(panel[k + "_10"][:, center, -1] / panel[k + "_5"][:, -1]) / 2
            )
    drift = {}
    for direction in ("x", "y"):
        for suffix in ("", "_cut", "_last", "_parallel"):
            key = direction + suffix
            gain, cosine = np.moveaxis(probe.sensitivity(panel[key].sum(axis=1)), -1, 0)
            drift[key] = {
                area: {"gain": describe(gain[:, i], 0), "cosine": describe(cosine[:, i], 0)}
                for i, area in enumerate(probe.REGIONS)
            }
    return {
        "error": error,
        "charge": charge,
        "drift": drift,
        "max_self_rms": float(panel["self_diff"].max()),
    }


def validate_control(panel, scores):
    c8.require(scores.shape == (16, 2 + c8_control.DRAWS), "Missing orientation controls")
    np.testing.assert_allclose(scores[:, 0], panel["mse_full"][:, 1].mean(axis=1), rtol=1e-4)
    np.testing.assert_allclose(scores[:, 1], panel["mse_no_xy"][:, 1].mean(axis=1), rtol=1e-4)
    ratio = scores[:, 1:] / scores[:, :1]
    typical = np.median(ratio[:, 1:], axis=1)
    return {
        "cut": describe(ratio[:, 0]),
        "rotated": describe(typical),
        "cut_over_rotated": describe(ratio[:, 0] / typical),
        "larger_than_all": int((ratio[:, 0] > ratio[:, 1:].max(axis=1)).sum()),
    }


def reduce(root):
    ids = [c.sid for c in exports.cohort("validation")]
    info, panel = load(root / "validation", "validation")
    pilot, train = load(root / "pilot", "pilot")
    c8.require(pilot["weights"] == info["weights"], "Checkpoint summaries differ")
    weights = info["weights"].copy()
    v = np.asarray(weights.pop("right_vectors"))
    np.testing.assert_allclose(v @ v.T, np.eye(4), atol=1e-12)
    weights["input_fraction"] = ((v.reshape(4, 9, 8) ** 2).sum(axis=(0, 2)) / 4).tolist()
    for key in ("control", "field"):
        q = json.loads((root / (key + ".json")).read_bytes())
        c8.require(q["checkpoint"] == c8.CHECKPOINT and set(q["runs"]) == set(ids), "Missing runs")
        records = [q["runs"][i] for i in ids]
        if key == "control":
            control = validate_control(panel, np.array(records))
        else:
            field = {}
            for source in ("solver", "model"):
                for region in probe.REGIONS:
                    for kind in ("level", "step"):
                        level = [r[source][region][kind] for r in records]
                        field[f"{source}_{region}_{kind}"] = {
                            name: describe([v[name] for v in level])
                            for name in ("cosine", "shifted", "relative_error", "rms_ratio")
                        }
    replay = []
    for sid in ids:
        with np.load(root / "validation" / f"{sid}-99.npz", allow_pickle=False) as z:
            replay.append(float(z["replay_diff"]))
    return {
        "checkpoint": c8.CHECKPOINT,
        "origins": c8.ORIGINS,
        "device": info["device"],
        "runs": len(ids),
        "replay_rms": describe(replay),
        "weights": weights,
        "pilot": summarize(train),
        "validation": summarize(panel),
        "orientation": control,
        "polarization": field,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summary = reduce(args.root)
    with args.out.open("x") as f:
        json.dump(summary, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
