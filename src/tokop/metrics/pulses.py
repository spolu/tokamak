"""Offline audit of realized beam events. No pulse search on test data or outcome-based event choice."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from tokop.data.source import RAW, digest, store_digest
from tokop.data.tokamark import adapt, coordinates, loader
from tokop.data.windows import PROFILES, Windows, features
from tokop.metrics.scores import baseline
from tokop.metrics.study import MODELS, OUT, ROOT, SEEDS, Study
from tokop.run import predict, save_json

RULES = Path("configs/pulses.yaml")


def beam_events(power, cfg):
    """Use full 4 kHz trace, not just the ten sampled windows. Require finite pre and post power."""
    quiet = 4 * cfg["quiet_before_ms"]
    follow = 4 * cfg["follow_ms"]
    on = power >= cfg["power_threshold_W"]
    for i in np.flatnonzero(on[1:] & ~on[:-1]) + 1:
        if i < quiet or i + follow > len(on) or not np.isfinite(power[i - quiet : i + follow]).all():
            continue
        if on[i - quiet : i].any():
            continue
        after = on[i : i + follow]
        width = int(np.argmax(~after)) if not after.all() else follow
        if width < 4 * cfg["min_on_ms"]:
            continue
        if width == follow:
            kind = "sustained"
        elif width <= 4 * cfg["max_isolated_ms"] and not after[width:].any():
            kind = "isolated"
        else:
            kind = "other"
        yield kind, int(i), width


def band(values, coords, cfg):
    selected = values[..., np.abs(coords - cfg["test_R_m"]) <= cfg["half_band_m"] + 1e-8]
    enough = np.isfinite(selected).sum(-1) >= cfg["min_channels"]
    medians = np.nanmedian(np.where(enough[..., None], selected, 0), axis=-1)
    return np.where(enough, medians, np.nan)


def arrival(trace, threshold, consecutive):
    if not np.isfinite(trace).all():
        raise ValueError("Incomplete trace cannot establish nonarrival")
    above = np.lib.stride_tricks.sliding_window_view(trace > threshold, consecutive)
    hits = np.flatnonzero(above.all(axis=1))
    return int(hits[0]) if hits.size else None


def outcomes(traces, history, multiple, cfg):
    ref = history.mean(1)
    thresholds = ref + multiple * history.std(1, ddof=1)
    indices = [arrival(y, t, cfg["consecutive"]) for y, t in zip(traces, thresholds, strict=True)]
    delta = traces - ref[:, None]
    return (
        np.array([-1 if hit is None else hit for hit in indices]),
        delta.max(1),
        np.sign(delta[np.arange(len(delta)), np.abs(delta).argmax(1)]),
    )


def compare(truth, pred, min_shots):
    actual, peaks, sign = truth
    forecast, pred_peaks, pred_sign = pred
    both = (actual >= 0) & (forecast >= 0)
    err = pred_peaks - peaks
    return {
        "joint_arrivals": int(both.sum()),
        "missed": int(((actual >= 0) & (forecast < 0)).sum()),
        "false_arrivals": int(((actual < 0) & (forecast >= 0)).sum()),
        "correct_nonarrivals": int(((actual < 0) & (forecast < 0)).sum()),
        "arrival_mae_ms": float(np.abs(actual[both] - forecast[both]).mean() * 5)
        if both.sum() >= min_shots
        else None,
        "peak_mae_eV": float(np.abs(err).mean()),
        "peak_bias_eV": float(err.mean()),
        "sign_errors": int((pred_sign != sign).sum()),
    }


def select(dataset, i, shot, coords, label, onset, cfg):
    temp = shot[PROFILES[0]]
    pos = np.searchsorted(temp["time"], onset - 1e-8)
    if pos < cfg["baseline_frames"]:
        return "short_history", None
    history = band(temp["values"][:, pos - cfg["baseline_frames"] : pos].T, coords, cfg)
    if not np.isfinite(history).all() or history.std() == 0:
        return "invalid_baseline", None
    # Select the last cut before onset with the last pre-event observation as input.
    # test_mode=False disables the upstream filter on future labels for event selection.
    row = None
    for candidate in dataset._process_shot(shot_idx=i):
        if candidate["t_cut"] > onset + 1e-8:
            break
        if abs(candidate["input"][PROFILES[0]]["time"][0] - temp["time"][pos - 1]) < 1e-7:
            row = candidate
    if row is None:
        return "unaligned_or_short", None
    window = adapt([row], label, coords, "Thomson major radius (m)")
    if not (np.isfinite(window.actuator_x).all() and np.isfinite(window.actuator_t).all()):
        return "incomplete_controls", None
    if not (
        -1e-7 <= window.target_t[0, 0, 0] - onset < 0.005 + 1e-7
        and np.allclose(np.diff(window.actuator_t, axis=1), 0.00025, atol=1e-7)
        and np.allclose(np.diff(window.target_t, axis=1), 0.005, atol=1e-7)
    ):
        return "unaligned_or_short", None
    return "selected", (window, history)


def scan_shots(ids, campaigns, hashes, cfg):
    dataset = loader(ids)
    dataset.test_mode = False
    eligible = defaultdict(list)
    reasons = defaultdict(Counter)
    subjects = defaultdict(set)
    widths = defaultdict(set)
    missing = 0
    for i, sid in enumerate(ids):
        if i % 250 == 0:
            print(f"Screening NBI {i}/{len(ids)}", flush=True)
        if store_digest(RAW / f"{sid}.zarr") != hashes[str(sid)]:
            raise ValueError(f"Shot {sid} differs from training audit")
        if dataset.get_shot_id(idx=i) != sid:
            raise ValueError("Unexpected upstream shot order")
        shot = dataset.base[i]
        power = shot["summary-power_nbi"]
        if not len(power["time"]) or not np.isfinite(power["values"]).any():
            missing += 1
            continue
        np.testing.assert_allclose(np.diff(power["time"]), 0.00025, atol=1e-7)
        np.testing.assert_allclose(np.diff(shot[PROFILES[0]]["time"]), 0.005, atol=1e-7)
        coords, unit = coordinates(sid)
        if unit != "Thomson major radius (m)":
            raise ValueError("Pulse analysis requires physical diagnostic coordinates")
        chosen = set()
        for kind, index, width in beam_events(power["values"].ravel(), cfg):
            subjects[kind].add(sid)
            widths[kind].add(width)
            if kind == "other" or kind in chosen:
                reasons[kind]["excluded_shape_or_repeat"] += 1
                continue
            reason, pair = select(dataset, i, shot, coords, campaigns[sid], power["time"][index], cfg)
            reasons[kind][reason] += 1
            if pair is not None:
                chosen.add(kind)
                eligible[kind].append(pair)
    counts = {
        kind: {
            "candidate_shots": len(subjects[kind]),
            "on_duration_ms": sorted(x / 4 for x in widths[kind]),
            "events": dict(reasons[kind]),
        }
        for kind in ("isolated", "sustained", "other")
    }
    return eligible, {"shots": len(ids), "missing_nbi": missing, "screen": counts}


def scan(study, cfg):
    hashes = json.loads((ROOT / "data/manifest.json").read_text())["store_sha256"]
    campaigns = dict(zip(study.windows.shot_id, study.windows.campaign, strict=True))
    return scan_shots(study.ids, campaigns, hashes, cfg)


def evaluate_events(study, pairs, cfg):
    result = {"selected_shots": len(pairs), "timing": "insufficient_cohort"}
    if not pairs:
        return result
    windows = Windows.concat([w for w, _ in pairs])
    history = np.stack([h for _, h in pairs])
    coords = windows.channel_coords[0]
    np.testing.assert_allclose(
        windows.channel_coords, np.broadcast_to(coords, windows.channel_coords.shape)
    )
    target = band(windows.target_y[..., 0], coords, cfg)
    good = np.isfinite(target).all(1)
    result.update(
        ambiguous=int((~good).sum()),
        scorable_shots=int(good.sum()),
        scorable_ids=windows.shot_id[good].tolist(),
    )
    if not good.any():
        return result
    w = windows.take(good)
    target, history = target[good], history[good]
    # A last-frame maximum gives no observation of decay after the peak.
    result["peak_at_last_frame"] = int((target.argmax(1) == target.shape[1] - 1).sum())
    result["observed_mean_peak_eV_above_baseline"] = float((target.max(1) - history.mean(1)).mean())

    def measured_band(pred):
        # Apply the same receiving-channel mask after inference, never as an input.
        return band(np.where(w.target_mask[..., 0], pred[..., 0], np.nan), coords, cfg)

    forecasts = {"persistence": measured_band(baseline(w, study.stats, "persistence"))}
    tensors = features(w, study.stats, "benchmark_replay")
    for name in MODELS:
        for seed in SEEDS:
            pred = predict(study.model(seed, name), tensors, study.stats, 64, "cpu")
            forecasts[f"{name}-{seed}"] = measured_band(pred)
    for multiple in [cfg["threshold_sd"], *cfg["sensitivity_sd"]]:
        truth = outcomes(target, history, multiple, cfg)
        scores = {
            key: compare(truth, outcomes(p, history, multiple, cfg), cfg["min_shots"])
            for key, p in forecasts.items()
        }
        result[f"{multiple}sd"] = {"observed_arrivals": int((truth[0] >= 0).sum()), "scores": scores}
        if (
            multiple == cfg["threshold_sd"]
            and min(s["joint_arrivals"] for k, s in scores.items() if k != "persistence")
            >= cfg["min_shots"]
        ):
            result["timing"] = "eligible_for_paired_review"
    return result


def analyze():
    study = Study()
    cfg = yaml.safe_load(RULES.read_text())
    eligible, audit = scan(study, cfg)
    audit["protocol_sha256"] = digest(RULES)
    for kind in ("isolated", "sustained"):
        audit[kind] = evaluate_events(study, eligible[kind], cfg)
    save_json(OUT / "pulses.json", audit)
    print(audit["screen"])
    for kind in ("isolated", "sustained"):
        print(kind, audit[kind]["timing"], audit[kind].get("scorable_shots", 0))


if __name__ == "__main__":
    torch.set_num_threads(2)
    analyze()
