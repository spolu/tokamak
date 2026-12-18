"""E0: fit train32 scales and score the fixed 16 validation runs. No network or model."""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from e0 import floor, moment9, review
from e0.fetch import atomic
from e0.manifest import PILOT, PIN, digest
from e0.physics import CORE
from e0.reference import HISTORY, LOCATIONS, RHO, WINDOW
from e0.train32 import increment, validation_runs


def cohorts():
    train = tuple(sorted((*PILOT, *(r["id"] for r in increment()))))
    groups = {}
    for row in validation_runs():
        groups.setdefault(row["shape_block"], []).append(row["id"])
    valid = tuple(sorted(sid for rows in groups.values() for sid in rows))
    if len(set(train)) != 32 or len(set(valid)) != 16 or set(valid).intersection(train):
        raise ValueError("Invalid training/validation split")
    return train, valid, {k: tuple(sorted(v)) for k, v in sorted(groups.items())}


def load(folders, *, validation):
    """Audit the summaries before using their sums. Bind each to its actual run."""
    train, valid, _ = cohorts()
    ids = valid if validation else train
    if set(folders) != set(ids):
        raise ValueError("Wrong folders for this cohort")
    rows = {}
    for sid in ids:
        options = {"extension": not validation and sid not in PILOT, "validation": validation}
        who, info = review.audit_export(folders[sid], **options)
        path = folders[sid] / "summary" / "reference.npz"
        name, row = floor.load(path, **options)
        if who != sid or name != sid or info["report"] != str(row["report_hash"]):
            raise ValueError("Run or export changed")
        cells = int(np.prod(info["cells"]))
        if (
            tuple(info["cells"]) != (36, 24, 16)
            or row["forecast_cells"] != row["forecast_origins"] * cells
            or row["cell_count"] != info["clocks"]["core"]["count"] * cells
        ):
            raise ValueError("Wrong persistence support")
        rows[sid] = row
    return rows


def reports(rows, ids):
    """Require correct membership even if two folders or rows were swapped."""
    if set(rows) != set(ids) or any(str(rows[i]["id"]) != i for i in ids):
        raise ValueError("Wrong run identities")
    result = {i: str(rows[i]["report_hash"]) for i in ids}
    if len(set(result.values())) != len(ids) or not all(
        re.fullmatch("[0-9a-f]{64}", h) for h in result.values()
    ):
        raise ValueError("Missing or repeated export reports")
    return result


def training_reference(rows, ids, limits):
    """Calibrate absolute discrepancies on train32, never on a validation window."""
    pairs = {sid: floor.pair(rows[sid], limits) for sid in ids}
    for sid, pair in pairs.items():
        review.check_transport(rows[sid], pair)
    flux = {
        location: {
            key: float(np.median([abs(pair[location]["A"][key]) for pair in pairs.values()]))
            for key in ("Gammae", "Gammai", "Qe", "Qi")
        }
        for location in LOCATIONS
    }
    return {"median_abs_flux_A": flux, "discrepancies": floor.aggregate(pairs, ids=ids)}


def fit(rows, fields):
    """Pool all training frame cells; estimate extreme-event thresholds from A only."""
    train, _, _ = cohorts()
    if set(rows) != set(train) or fields not in (CORE, moment9.FIELDS):
        raise ValueError("Fit requires exactly train32 and a known field order")
    cells = sum(int(rows[i]["cell_count"]) for i in train)
    if cells <= 0 or any(int(r["cell_count"]) <= 0 for r in rows.values()):
        raise ValueError("Invalid training support")

    def pooled(key):
        values = np.stack([rows[s][key] for s in train]).astype(np.float64)
        if (
            values.shape != (len(train), len(fields))
            or not np.isfinite(values).all()
            or (key == "squares" and np.any(values < 0))
        ):
            raise ValueError("Invalid field sums")
        return values.sum(axis=0) / cells

    mean = pooled("total")
    var = pooled("squares") - mean**2
    if not np.all(np.isfinite(var) & (var > 0)):
        raise ValueError("Degenerate training scale")
    invalid = [s for s in train if "Te" not in rows[s]]
    limits = None if invalid else floor.thresholds(rows, train32=True)
    return {
        "fields": list(fields),
        "cell_count": cells,
        "mean": mean.tolist(),
        "std": np.sqrt(var).tolist(),
        "thresholds": None if invalid else {k: v.tolist() for k, v in limits.items()},
        "invalid_training_midplane": invalid,
        "reference": None if invalid else training_reference(rows, train, limits),
    }


def freeze(training):
    """Called before opening validation summaries. Parameters include no validation statistics."""
    train, _, _ = cohorts()
    evidence = reports(training, train)
    projected = {k: floor.moment_run(v) for k, v in training.items()}
    return {
        "manifest_sha256": PIN,
        "training_reports": evidence,
        "training_origins": {i: int(training[i]["forecast_origins"]) for i in train},
        "window_frames": WINDOW,
        "block_frames": floor.BLOCK,
        "moment9": fit(projected, moment9.FIELDS),
        "core": fit(training, CORE),
    }


def calibration(frozen):
    """Public training-only handoff. Exclude individual export receipts and measurements."""
    train, _, _ = cohorts()
    if frozen["manifest_sha256"] != PIN or set(frozen["training_reports"]) != set(train):
        raise ValueError("Wrong calibration cohort")
    out = {
        "training_ids": list(train),
        "history_frames": HISTORY,
        "eligible_origins": sum(frozen["training_origins"].values()),
        "statistics": "population mean and std over all training frame cells, native units",
        "thresholds": "3 times median training A-window fluctuation RMS, per radius",
        "r_over_a": dict(zip(LOCATIONS, RHO, strict=True)),
        "threshold_order": list(LOCATIONS),
    }
    for key in ("moment9", "core"):
        scale = frozen[key]
        ref = scale["reference"]
        out[key] = {k: scale[k] for k in ("fields", "cell_count", "mean", "std", "thresholds")}
        out[key]["median_abs_flux_A"] = None if ref is None else ref["median_abs_flux_A"]
    return out


def persistence(rows, scales, ids):
    """Equal run weights, even when the number of eligible targets differs."""
    if set(rows) != set(ids) or len(ids) != len(set(ids)) or not ids:
        raise ValueError("Incomplete persistence support")
    std = np.asarray(scales["std"], dtype=np.float64)
    if std.shape != (9,) or not np.all(np.isfinite(std) & (std > 0)):
        raise ValueError("Invalid frozen scale")
    mse = {}
    for sid in ids:
        row = rows[sid]
        n = int(row["forecast_cells"])
        delta = np.asarray(row["forecast_delta_squared"], dtype=np.float64)
        if (
            not 0 < int(row["forecast_origins"]) <= n < int(row["cell_count"])
            or delta.shape != std.shape
            or not np.all(np.isfinite(delta) & (delta >= 0))
        ):
            raise ValueError("Invalid validation increments")
        mse[sid] = (delta / n / std**2).tolist()
    values = np.mean(list(mse.values()), axis=0)
    return {
        "fields": scales["fields"],
        "mse": values.tolist(),
        "next_frame_loss": float(values.mean()),
        "mse_by_run": mse,
        "origins": {sid: int(rows[sid]["forecast_origins"]) for sid in ids},
        "influence": {sid: floor.influence(rows[sid]) for sid in ids},
    }


def evaluate(rows, scales):
    _, valid, groups = cohorts()
    if set(rows) != set(valid):
        raise ValueError("Expected all 16 validation runs")
    invalid = [sid for sid in valid if "Te" not in rows[sid]]
    pairs, checks = {}, {}
    if scales["thresholds"] is not None:
        limits = {k: np.asarray(v, dtype=np.float64) for k, v in scales["thresholds"].items()}
        if set(limits) != set(floor.SIGNALS) or any(
            v.shape != (len(LOCATIONS),) or not np.all(np.isfinite(v) & (v > 0))
            for v in limits.values()
        ):
            raise ValueError("Invalid training thresholds")
        for sid in valid:
            if sid not in invalid:
                pairs[sid] = floor.pair(rows[sid], limits)
                checks[sid] = review.check_transport(rows[sid], pairs[sid])

    def subset(ids):
        data = {s: rows[s] for s in ids}
        result = {"persistence": persistence(data, scales, ids)}
        missing = [sid for sid in ids if sid not in pairs]
        if missing:
            result["inconclusive_physics"] = missing
        else:
            result["summary"] = floor.aggregate({s: pairs[s] for s in ids}, ids=ids)
        return result

    return {
        **subset(valid),
        "groups": {name: subset(ids) for name, ids in groups.items()},
        "runs": pairs,
        "covariance_check": checks,
        "invalid_validation_midplane": invalid,
        "invalid_training_midplane": scales["invalid_training_midplane"],
    }


def score(validation, frozen):
    train, valid, _ = cohorts()
    evidence = reports(validation, valid)
    training = frozen["training_reports"]
    if (
        frozen["manifest_sha256"] != PIN
        or set(training) != set(train)
        or len(set(training.values())) != len(train)
        or not all(re.fullmatch("[0-9a-f]{64}", h) for h in training.values())
        or set(training.values()).intersection(evidence.values())
        or frozen["window_frames"] != WINDOW
        or frozen["block_frames"] != floor.BLOCK
        or frozen["moment9"]["cell_count"] != frozen["core"]["cell_count"]
    ):
        raise ValueError("Wrong training evidence or support")
    for key, fields in (("moment9", moment9.FIELDS), ("core", CORE)):
        scales = frozen[key]
        mean = np.asarray(scales["mean"], dtype=np.float64)
        bad = scales["invalid_training_midplane"]
        if (
            tuple(scales["fields"]) != fields
            or scales["cell_count"] <= 0
            or mean.shape != (9,)
            or not np.isfinite(mean).all()
            or not set(bad) <= set(train)
            or bool(bad) != (scales["thresholds"] is None)
        ):
            raise ValueError("Invalid training scales or field order")
    return {
        "manifest_sha256": PIN,
        "validation_reports": evidence,
        "windows": {
            i: {
                "revision": str(validation[i]["reference_revision"]),
                "time_s": validation[i]["time_s"][[0, WINDOW - 1, WINDOW, -1]].tolist(),
            }
            for i in valid
        },
        "moment9": evaluate({i: floor.moment_run(v) for i, v in validation.items()}, frozen["moment9"]),
        "core": evaluate(validation, frozen["core"]),
    }


def table(scores):
    _, valid, groups = cohorts()
    lines = [
        "# E0 · Validation baselines",
        "",
        "Training scales and window A extreme thresholds: train32 only. No model fitted.",
        "A and B are consecutive 200 µs windows of one trajectory, not independent repeats.",
        "The forecast state is moment9. Core diagnostics are a separate cross-check.",
        "All runs contribute equally. Edge, separatrix and SOL: r/a = 0.9, 1.0, 1.2.",
        "",
        "## +2 µs persistence · moment9",
        "",
        "| Field | All | " + " | ".join(groups) + " |",
        "|---|---:|---:|---:|",
    ]
    state = scores["moment9"]
    panels = [state["persistence"], *(state["groups"][g]["persistence"] for g in groups)]
    for i, field in enumerate(moment9.FIELDS):
        lines.append(f"| `{field}` | " + " | ".join(f"{p['mse'][i]:.8g}" for p in panels) + " |")
    lines.append("| **Loss** | " + " | ".join(f"**{p['next_frame_loss']:.8g}**" for p in panels) + " |")
    lines.append("| Origins | " + " | ".join(f"{sum(p['origins'].values()):,}" for p in panels) + " |")
    for key in ("moment9", "core"):
        record = scores[key]
        for label, ids in [("All validation", valid), *groups.items()]:
            item = record if ids == valid else record["groups"][label]
            origins = sum(item["persistence"]["origins"].values())
            lines.extend(["", f"## {key} · {label} ({len(ids)} runs, {origins:,} origins)"])
            lines.extend(floor.persistence_table(item["persistence"], validation=True))
            if "summary" in item:
                runs = {sid: record["runs"][sid] for sid in ids}
                lines.extend(["", *floor.physics_table({"summary": item["summary"], "runs": runs})])
            else:
                lines += ["", "Physics inconclusive: incomplete support. No subset substituted."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, help="Private directory with one audited folder per ID")
    parser.add_argument("out", type=Path, help="New private result directory")
    args = parser.parse_args()
    train, valid, _ = cohorts()
    args.out.mkdir(mode=0o700)
    scales = args.out / "train32.json"
    fitted = freeze(load({i: args.summaries / i for i in train}, validation=False))
    atomic(scales, fitted)
    atomic(args.out / "train32-scales.json", calibration(fitted))
    pin = digest(scales)
    val = load({i: args.summaries / i for i in valid}, validation=True)
    frozen = json.loads(scales.read_bytes())
    if pin != digest(scales) or frozen != fitted:
        raise ValueError("Training evidence changed")
    scores = score(val, frozen)
    scores["training_sha256"] = pin
    atomic(args.out / "validation.json", scores)
    (args.out / "validation.md").write_text(table(scores))


if __name__ == "__main__":
    os.umask(0o077)
    main()
