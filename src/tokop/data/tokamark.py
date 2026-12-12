"""Adapter around the pinned TokaMark loader, persistence script and evaluator."""

import contextlib
import io
import json
import random
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import yaml

from tokop.data.source import DATA, RAW, STATS_FILE, UPSTREAM, acquire, digest, inventory, upstream
from tokop.data.windows import CONTROLS, PROFILES, Windows, disjoint, uniform_indices
from tokop.metrics.scores import baseline, score
from tokop.run import save_json

TASK = "task_3-1"
SPLIT_SEED = 17


def membership():
    from MAST_tools.utils.path_utils import TEMPORAL_SPLIT_OUTLIER_METADATA_FILE
    from tokamark.data_split import get_train_test_val_shots
    from tokamark.tools.path import TEMPORAL_SPLIT_TOKAMARK_DATA_SPLITS_FILE

    path = TEMPORAL_SPLIT_TOKAMARK_DATA_SPLITS_FILE
    train, test, val = get_train_test_val_shots(data_splits_file_path=path)
    disjoint(train, val, test)
    campaigns = pd.read_csv(path).set_index("shot_id").campaign.to_dict()
    shots = pd.read_csv(UPSTREAM / STATS_FILE, usecols=["shot_id", "variable", "mean"])
    usable = shots[shots.variable.isin(PROFILES) & shots["mean"].notna()]
    counts = usable.groupby("shot_id").variable.nunique()
    eligible = set(counts[counts == len(PROFILES)].index)
    with open(TEMPORAL_SPLIT_OUTLIER_METADATA_FILE) as f:
        outliers = yaml.safe_load(f)
    eligible -= {sid for sid, bad in outliers.items() if set(PROFILES).intersection(bad)}
    splits = {}
    for key, ids in {"train": train, "val": val, "test": test}.items():
        splits[key] = sorted(eligible.intersection(ids))
        random.Random(SPLIT_SEED).shuffle(splits[key])
    if list(map(len, splits.values())) != [5641, 1357, 2004]:
        raise RuntimeError("Task membership differs from Table B.1")
    return splits, campaigns


@lru_cache
def temporal_stats():
    from tokamark.tasks import get_signals_metadata
    from tokamark.tools.path import TEMPORAL_SPLIT_SIGNALS_STATS_FILE

    stats = get_signals_metadata(TEMPORAL_SPLIT_SIGNALS_STATS_FILE)
    return {k: stats[k] for k in PROFILES + CONTROLS}


def loader(ids):
    from MAST_tools.utils.path_utils import TEMPORAL_SPLIT_OUTLIER_METADATA_FILE
    from tokamark.data import initialize_MAST_dataset, initialize_TokaMark_dataset
    from tokamark.tasks import get_task_config, get_task_metadata
    from tokamark.tools.path import TEMPORAL_SPLIT_SIGNALS_STATS_FILE

    cfg = get_task_config(TASK)
    metadata = get_task_metadata(cfg)
    # Upstream get_task_metadata defaults to random stats. Keep timing, use temporal moments.
    for role, names in zip(("input", "actuator", "output"), (PROFILES, CONTROLS, PROFILES)):
        assert tuple(metadata[role]) == names
        for key in names:
            temporal = temporal_stats()[key]
            assert metadata[role][key]["dt"] == temporal["dt"]
            metadata[role][key].update(temporal)
    shots = initialize_MAST_dataset(
        config_task=cfg,
        shots_list=ids,
        local_flag=True,
        use_std_scaling=False,
        use_nan_filling=False,
        stats_metadata_file_path=TEMPORAL_SPLIT_SIGNALS_STATS_FILE,
        remove_outliers=True,
        outlier_metadata_file=TEMPORAL_SPLIT_OUTLIER_METADATA_FILE,
        store_manager_settings={"base_local_data_path": str(RAW.resolve())},
    )
    return initialize_TokaMark_dataset(shots, metadata, cfg, test_mode=True, shuffle_windows=False)


def verify_stores(ids):
    """S3 is mutable. Cross-check array sizes, missing counts and means against pinned shot stats."""
    from collections import Counter

    import zarr

    table = pd.read_csv(UPSTREAM / STATS_FILE).set_index(["shot_id", "variable"])
    units = {name: Counter() for name in PROFILES + CONTROLS}
    for index, sid in enumerate(ids):
        if index % 250 == 0:
            print(f"Verifying stores {index}/{len(ids)}", flush=True)
        store = zarr.open_consolidated(RAW / f"{sid}.zarr", mode="r")
        for name, counts in units.items():
            ref = table.loc[(sid, name), :]
            key = name.replace("-", "/")
            if key not in store:
                if not pd.isna(ref["mean"]):
                    raise ValueError(f"{sid}: missing {name}")
                counts["absent"] += 1
                continue
            array = store[key]
            counts[array.attrs.get("units", "unspecified")] += 1
            v = array[:]
            avg = np.nanmean(v, dtype=np.float64) if np.isfinite(v).any() else np.nan
            if (
                v.size != ref["n_dim_shot"]
                or np.isnan(v).sum() != ref["n_nans_shot"]
                or not np.isclose(avg, ref["mean"], rtol=1e-5, equal_nan=True)
            ):
                raise ValueError(f"{sid}: {name} differs from pinned statistics")
    return units


def coordinates(shot):
    import zarr

    path = RAW / f"{shot}.zarr"
    store = zarr.open_consolidated(path, mode="r")
    group = store["thomson_scattering"]
    if "major_radius" not in group:
        return np.arange(120), "channel index"
    r = group["major_radius"]
    if r.attrs.get("units") != "m" or r.shape != (120,) or not np.all(np.diff(r[:]) > 0):
        raise ValueError(f"{shot}: unsupported radius map")
    return r[:], "Thomson major radius (m)"


def adapt(rows, campaign, coords, provenance):
    def stack(role, names, key="values"):
        return np.stack([np.stack([row[role][n][key].T for n in names], -1) for row in rows])

    n = len(rows)
    windows = Windows(
        np.array([r["shot_id"] for r in rows]),
        np.repeat(campaign, n),
        np.array([r["window_index"] for r in rows]),
        np.array([r["t_cut"] for r in rows]),
        stack("input", PROFILES, "time")[:, 0],
        stack("input", PROFILES)[:, 0],
        stack("actuator", CONTROLS, "time"),
        stack("actuator", CONTROLS),
        stack("output", PROFILES, "time"),
        stack("output", PROFILES),
        np.tile(coords, (n, 1)),
        np.repeat(provenance, n),
    )
    if windows.target_y.shape != (n, 10, 120, 2) or windows.actuator_x.shape != (n, 220, 4):
        raise ValueError("Unexpected TokaMark layout")
    if np.any(windows.profile_t >= windows.target_t[:, 0]) or np.any(
        windows.profile_t > windows.t0[:, None]
    ):
        raise ValueError("Profile leakage")
    for j, key in enumerate(PROFILES):
        for i, row in enumerate(rows):
            np.testing.assert_array_equal(windows.target_y[i, :, :, j].T, row["output"][key]["values"])
            np.testing.assert_array_equal(windows.profile_x[i, :, j], row["input"][key]["values"][:, 0])
    return windows


def extract(ids, campaigns, limit):
    dataset = loader(ids)
    batches, coverage = [], {}
    for i, sid in enumerate(ids):
        if i % 250 == 0:
            print(f"Extracting windows {i}/{len(ids)}", flush=True)
        rows = list(dataset._process_shot(shot_idx=i, filled_test_mode=False))
        coverage[sid] = len(rows)
        if rows:
            selected = [rows[j] for j in uniform_indices(len(rows), limit)]
            batches.append(adapt(selected, campaigns[sid], *coordinates(sid)))
    if not batches:
        raise RuntimeError(f"No upstream windows: {coverage}")
    return Windows.concat(batches), coverage


def upstream_scores(w, pred, rmse):
    from tokamark.evaluator import (
        WindowMetricsAccumulator,
        aggregate_windows_metrics,
        get_signals_metadata,
    )

    from tokop.data.windows import normalization

    acc = WindowMetricsAccumulator(task=TASK)
    for i, name in enumerate(PROFILES):
        acc.add_batch(
            y_target=w.target_y[..., i].transpose(0, 2, 1).reshape(len(pred), -1),
            y_pred=pred[..., i].transpose(0, 2, 1).reshape(len(pred), -1),
            shot_ids=w.shot_id,
            window_indices=w.window_index,
            feature_name=name,
        )
    _, shots, _ = aggregate_windows_metrics(acc.to_dataframe())
    # Deliberately mirror the unmodified evaluator (including its default std selection).
    _, std = normalization(get_signals_metadata(), PROFILES)
    expected = (rmse / std).mean(-1)
    np.testing.assert_allclose(shots.sort_index().NRMSE, expected, rtol=0, atol=1e-8)
    return {"nrmse": float(shots.NRMSE.mean()), "per_shot": {str(k): v for k, v in shots.NRMSE.items()}}


def parity(w):
    from scripts.persistence import persistence_evaluation_loop
    from tokamark.evaluator import WindowMetricsAccumulator, aggregate_windows_metrics
    from tokamark.tools.path import TEMPORAL_SPLIT_SIGNALS_STATS_FILE

    x = {name: torch.from_numpy(w.profile_x[..., i, None]) for i, name in enumerate(PROFILES)}
    y = {
        name: torch.from_numpy(w.target_y[..., i].transpose(0, 2, 1)) for i, name in enumerate(PROFILES)
    }
    batch = (torch.from_numpy(w.shot_id), torch.from_numpy(w.window_index), x, y)
    acc = WindowMetricsAccumulator(task=TASK)
    with contextlib.redirect_stdout(io.StringIO()):
        persistence_evaluation_loop([batch], list(PROFILES), TEMPORAL_SPLIT_SIGNALS_STATS_FILE, acc)
    _, shots, _ = aggregate_windows_metrics(acc.to_dataframe())
    stats = temporal_stats()
    ours = score(w, baseline(w, stats, "persistence"), stats, official=True)
    ref = float(shots.NRMSE.mean())
    diff = abs(ours["nrmse"] - ref)
    if not diff < 1e-4:
        raise RuntimeError(f"Persistence parity failed: {diff}")
    # Pinned mean branch references an uninitialized local. Use its explicit temporal mean formula.
    mean = score(w, baseline(w, stats, "mean"), stats, official=True)
    return {
        "upstream_persistence": ref,
        "persistence": ours["nrmse"],
        "abs_difference": diff,
        "mean": mean["nrmse"],
        "val_shots": len(shots),
        "val_windows": len(w.shot_id),
    }


def describe(w):
    sid = int(w.shot_id[0])
    md = json.loads((RAW / f"{sid}.zarr/.zmetadata").read_text())["metadata"]
    dt = np.diff(w.actuator_t, axis=1)
    np.testing.assert_allclose(dt[np.isfinite(dt)], 0.00025, atol=1e-7)
    np.testing.assert_allclose(
        np.diff(np.concatenate((w.profile_t[:, None], w.target_t), axis=1), axis=1), 0.005, atol=1e-7
    )
    return {
        "profile_dt_s": 0.005,
        "actuator_dt_s": 0.00025,
        "windows_without_profile": int((~w.profile_x_mask.any((1, 2))).sum()),
        "shot_id": sid,
        "campaign": str(w.campaign[0]),
        "window_index": int(w.window_index[0]),
        "cut_s": float(w.t0[0]),
        "input_s": w.profile_t[0].tolist(),
        "output_s": w.target_t[0].tolist(),
        "signals": {k: md.get(k.replace("-", "/") + "/.zattrs", {}) for k in PROFILES + CONTROLS},
        "geometry": str(w.geometry_provenance[0]),
        "bounds": w.channel_coords[0, [0, -1]].tolist(),
        "x_shape": list(w.profile_x[0].shape),
        "control_shape": list(w.actuator_x[0].shape),
        "target_shape": list(w.target_y[0].shape),
        "missing_input": (~w.profile_x_mask).sum((0, 1)).tolist(),
        "missing_actuators": np.isnan(w.actuator_x).sum((0, 1)).tolist(),
        "missing_targets": (~w.target_mask).sum((0, 1, 2)).tolist(),
    }


def audit(train_shots, val_shots, limit_gb, *, destination=DATA, full=False):
    upstream(fetch=True)
    manifest = inventory()
    print(
        f"v1: {manifest['archive_bytes']} bytes across {len(manifest['batches'])} tar files", flush=True
    )
    splits, campaigns = membership()
    if full:
        if destination.resolve() == DATA.resolve() or (train_shots, val_shots) != (5641, 1357):
            raise ValueError("Full cohort must use a separate audit directory")
    elif not (1 <= train_shots <= 1000 and 1 <= val_shots <= 100):
        raise ValueError("Pilot only: 1–1000 train shots, 1–100 validation shots")
    train, val = splits["train"][:train_shots], splits["val"][:val_shots]
    start = time.perf_counter()
    manifest.update(acquire(train + val, limit_gb))
    manifest.update(
        acquire_seconds=time.perf_counter() - start,
        split_seed=SPLIT_SEED,
        counts={k: len(v) for k, v in splits.items()},
        train=train,
        val=val,
    )
    start = time.perf_counter()
    manifest["verified_store_units"] = verify_stores(train + val)
    destination.mkdir(parents=True, exist_ok=True)
    for split, ids in [("train", train), ("val", val)]:
        w, coverage = extract(ids, campaigns, 10)
        print(split, len(w.shot_id), "windows;", len(set(w.shot_id)), "shots", flush=True)
        path = destination / f"{split}.npz"
        w.save(path)
        manifest[split + "_audit"] = {
            "eligible_windows": coverage,
            "sha256": digest(path),
            "example_and_missing": describe(w),
        }
    manifest["preprocessing_seconds"] = time.perf_counter() - start
    manifest["parity"] = parity(w)
    save_json(destination / "manifest.json", manifest)
    print(manifest["parity"], flush=True)


def prepared(split, *, source=DATA):
    upstream()
    m = json.loads((source / "manifest.json").read_text())
    path = source / f"{split}.npz"
    if not (m["parity"]["abs_difference"] < 1e-4 and m[split + "_audit"]["sha256"] == digest(path)):
        raise RuntimeError("Re-run audit before comparing models")
    cohort = {
        "type": "mast",
        "split": "val",
        "task": TASK,
        "sampling": "temporal, up to 10 uniform windows/shot",
        "train_sha256": m["train_audit"]["sha256"],
        "val_sha256": m["val_audit"]["sha256"],
    }
    return Windows.load(path), temporal_stats(), cohort
