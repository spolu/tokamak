"""Frozen development holdouts and input-only normalizers within the original train partition."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from tokop.cli.budget import atomic_json
from tokop.data.full import DATA, REPORT
from tokop.data.source import STATS_FILE, UPSTREAM, digest, upstream
from tokop.data.windows import CONTROLS, PROFILES, disjoint

PRIVATE = Path("artifacts/runs/next/regimes")
PUBLIC = Path("artifacts/next/10-splits.json")
STATS = UPSTREAM / STATS_FILE
SCALARS = ("beam", "density", "current", "elongation")
TASKS = (*SCALARS, "campaign")
WINDOWS = 10


def descriptors(x):
    """One retrospective descriptor per shot. No outcome arrays."""
    density = x["profile_x"][:, :, 1]
    measured = np.isfinite(density)
    count = measured.sum(axis=1)
    mean = np.where(measured, density, 0.0).sum(axis=1) / np.maximum(count, 1)
    usable = np.where(count >= 12, mean, np.nan).reshape(-1, WINDOWS)
    eligible = np.isfinite(usable).sum(axis=1) >= 3
    location = np.full(len(usable), np.nan)
    location[eligible] = np.nanmedian(usable[eligible], axis=1)

    current = x["actuator_x"][:, :201, 0]
    t = x["actuator_t"][:, :201, 0]
    complete = np.isfinite(current).all(1) & np.isfinite(t).all(1)
    complete &= np.all(np.isclose(np.diff(t, axis=1), 0.00025, rtol=0, atol=1e-9), axis=1)
    ok = complete & (t[:, 0] >= 0.1) & (current[:, 0] >= 2e5) & (current[:, -1] >= 2e5)
    delta = abs(current[:, -1] - current[:, 0])
    ramp = np.where(ok, delta, -np.inf).reshape(-1, WINDOWS)
    return location, np.where(np.isfinite(ramp).sum(1) >= 2, ramp.max(1), np.nan)


def partition(task, descriptor, ids):
    if task == "campaign":
        keep = np.isin(descriptor, ["M5", "M6", "M7"])
        shifted = descriptor == "M7"
        threshold = "M7"
    elif task in SCALARS:
        keep = np.isfinite(descriptor)
        threshold = float(np.quantile(descriptor[keep], 0.9)) if keep.any() else None
        shifted = keep & (descriptor >= threshold) if threshold is not None else keep
    else:
        raise ValueError(task)
    other = ids[keep & ~shifted]
    sets = {
        "fit": other[350:],
        "selection": other[:100],
        "control": other[100:350],
        "shift": ids[shifted],
        "excluded": ids[~keep],
    }
    disjoint(*sets.values())
    if set(np.concatenate(list(sets.values()))) != set(ids) or len(set(ids)) != len(ids):
        raise ValueError("Missing or repeated shots")
    return sets, threshold


def moments(x, fit_ids):
    """Population moments over observed inputs only; no selection, control or shifted values."""
    fit = np.isin(x["shot_id"], fit_ids)
    if set(x["shot_id"][fit]) != set(fit_ids):
        raise ValueError("Unknown fitting shot")
    result = {}
    past = x["actuator_t"] < x["t0"][:, None, None]
    for names, key in ((PROFILES, "profile_x"), (CONTROLS, "actuator_x")):
        for j, name in enumerate(names):
            v = x[key][:, :, j]
            valid = np.isfinite(v) & fit[:, None]
            if key == "actuator_x":
                valid &= past[:, :, j] & np.isfinite(x["actuator_t"][:, :, j])
            values = v[valid]
            if not len(values) or not np.isfinite(values).all() or not values.std() > 0:
                raise ValueError(f"No usable training variation: {name}")
            result[name] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "count": len(values),
            }
    return result


def inputs():
    upstream()
    audit = json.loads((REPORT / "audit.json").read_text())
    path = DATA / "train.npz"
    if (
        digest(DATA / "manifest.json") != audit["manifest_sha256"]
        or digest(path) != audit["sha256"][path.name]
        or digest(STATS) != "82fd3e4a7a1d925c675a263aad221d66015481dc5f57d5b674310cfce282acc6"
    ):
        raise ValueError("Changed benchmark")
    manifest = json.loads((DATA / "manifest.json").read_text())
    ids = np.array(manifest["train"])
    if len(ids) != 5641 or len(np.unique(ids)) != len(ids):
        raise ValueError("Unexpected train cohort")
    with np.load(path) as arrays:
        x = {
            k: arrays[k] for k in ("shot_id", "campaign", "profile_x", "actuator_t", "actuator_x", "t0")
        }
    np.testing.assert_array_equal(x["shot_id"], np.repeat(ids, WINDOWS))
    campaigns = x["campaign"][::WINDOWS]
    np.testing.assert_array_equal(x["campaign"], np.repeat(campaigns, WINDOWS))
    # Restrict the pinned metadata to training IDs and two frozen fields before computing any statistic.
    cols = ["summary-power_nbi", "equilibrium-elongation"]
    chunks = pd.read_csv(STATS, usecols=["shot_id", "variable", "mean"], chunksize=25000)
    frame = pd.concat([chunk[chunk.shot_id.isin(ids) & chunk.variable.isin(cols)] for chunk in chunks])
    meta = frame.pivot(index="shot_id", columns="variable", values="mean").reindex(ids)
    density, current = descriptors(x)
    return (
        ids,
        x,
        {
            "beam": meta[cols[0]].to_numpy(),
            "density": density,
            "current": current,
            "elongation": meta[cols[1]].to_numpy(),
            "campaign": campaigns,
        },
    )


def shifts(mask, variables):
    out = {}
    for k in SCALARS:
        a = variables[k][mask]
        good = a[np.isfinite(a)]
        out[k] = {"shots": len(good), "median": float(np.median(good)) if len(good) else None}
    names, counts = np.unique(variables["campaign"][mask], return_counts=True)
    out["campaign"] = dict(zip(names.tolist(), counts.tolist(), strict=True))
    return out


def main():
    ids, x, variables = inputs()
    summary = {
        "train_sha256": digest(DATA / "train.npz"),
        "metadata_sha256": digest(STATS),
        "script_sha256": digest(Path(__file__)),
        "train_shots": len(ids),
        "tasks": {},
    }
    private = {}
    for name in TASKS:
        sets, threshold = partition(name, variables[name], ids)
        eligible = len(sets["fit"]) >= 2000 and len(sets["shift"]) >= 200
        short = summary["tasks"][name] = {
            "threshold": threshold,
            "eligible": eligible,
            "shots": {k: len(v) for k, v in sets.items()},
            "descriptors": {k: shifts(np.isin(ids, v), variables) for k, v in sets.items()},
        }
        private[name] = {"ids": {k: v.tolist() for k, v in sets.items()}}
        if eligible:
            stats = moments(x, sets["fit"])
            private[name]["stats"] = stats
            short["normalizer_input_counts"] = {k: v["count"] for k, v in stats.items()}
        print(name, threshold, short["shots"], "eligible", eligible, flush=True)
    summary["overlapping_shift_shots"] = {
        a: {b: len(set(private[a]["ids"]["shift"]) & set(private[b]["ids"]["shift"])) for b in TASKS}
        for a in TASKS
    }
    path = PRIVATE / "split.json"
    if path.exists() and json.loads(path.read_text()) != private:
        raise ValueError("Changed development split; preserve the prior definition")
    atomic_json(path, private)
    summary["split_sha256"] = digest(path)
    atomic_json(PUBLIC, summary)


if __name__ == "__main__":
    os.umask(0o077)
    main()
