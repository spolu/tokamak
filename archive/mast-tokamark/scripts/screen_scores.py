"""Offline evaluation of the matched actuator and history screens. No test access."""

import argparse
from pathlib import Path

import followup_scores as ref
import information as info
import numpy as np
import screen_gpu as gpu
import torch

from tokop.cli.budget import PER_FIT, TOTAL, atomic_json
from tokop.data.full import load_data
from tokop.data.source import digest
from tokop.metrics.campaign import profile_scores
from tokop.metrics.pulses import band, compare, outcomes
from tokop.metrics.scores import score
from tokop.run import predict

PUBLIC = Path("artifacts/next")


def contrasts(stage, plan):
    spec = plan["stages"][stage]
    if stage == "actuator":
        prefixes = [*spec["reference_future"], *spec["future"]]
        changes = spec["contrasts"]
    elif stage == "memory":
        prefixes = [f"h{n}" for n in spec["frames"]]
        changes = [(f"h{n}", "h1") for n in spec["frames"][1:]]
    else:
        raise ValueError(stage)
    models = spec["architectures"]
    others = models[1:]
    pairs = [(p + a, p + "local") for p in prefixes for a in others]
    if stage == "memory":
        pairs.extend((p + "fno12", p + "dilated") for p in prefixes)
    for x, y in changes:
        pairs.extend((x + m, y + m) for m in models)
        pairs.extend((x + a, x + "local", y + a, y + "local") for a in others)
    return pairs


def check_stage(stage, root):
    path = root / "campaign"
    if (root / "complete").read_text().strip() != digest(path / "campaign.json"):
        raise ValueError("Unverified completion")
    spec = ref.read(path / "campaign.json")
    plan, configs = info.arms(stage)
    if (
        spec["plan"] != plan
        or spec["stage"] != stage
        or spec["configs"] != configs
        or spec["software"] != gpu.software(stage)
    ):
        raise ValueError("Changed inputs or screen")
    original = ref.read(ref.ORIGINAL / "campaign.json")
    if any(spec[k] != original[k] for k in ("gpu", "torch", "cuda", "precision", "cudnn_benchmark")):
        raise ValueError("Environment changed")
    ledger = ref.read(path / "budget.json")
    expected = {f"{m}-{seed}" for m in configs for seed in plan["seeds"]}
    if (
        set(ledger) != (expected | {"setup"})
        or not 0 < sum(ledger.values()) <= TOTAL
        or any(not 0 < ledger[k] <= PER_FIT for k in expected)
    ):
        raise ValueError("Invalid stage ledger")
    return spec, ledger


def pulse(w, history, pred):
    cfg = ref.CFG
    coords = w.channel_coords[0]
    gold = band(w.target_y[..., 0], coords, cfg)
    estimated = band(np.where(w.target_mask[..., 0], pred[..., 0], np.nan), coords, cfg)
    result = {}
    for sd in (2, 3, 4):
        t = outcomes(gold, history, sd, cfg)
        p = outcomes(estimated, history, sd, cfg)
        row = compare(t, p, cfg["min_shots"])
        row["arrival_errors_ms"] = {
            str(s): 5 * abs(int(a) - int(b))
            for s, a, b in zip(w.shot_id, t[0], p[0], strict=True)
            if a >= 0 and b >= 0
        }
        row["peak_errors_eV"] = dict(zip(map(str, w.shot_id), abs(t[1] - p[1]).tolist(), strict=True))
        result[f"{sd}sd"] = row
    return result


def screen_fit(path, cfg, seed, data, h):
    audit, selection, w, cases = data
    row = gpu.verified(path)
    model, best = gpu.load_best(path, cfg, seed, audit, "cpu")
    if best != row["epoch"] or row["checked_windows"] != cfg["batch_size"]:
        raise ValueError("Changed epoch or input check")
    row["curve"] = ref.read(path / "curve.json")
    row["fitted_mask_check"] = row["checked_windows"]
    sample = h["selection"]
    info.invariant(
        selection.take(slice(0, 32)),
        audit["stats"],
        cfg,
        None if sample is None else sample[:32],
        model=model,
    )
    raw = np.load(path / "pred.npy", mmap_mode="r")
    labels = ["isolated", "sustained"]
    layout = [["report", len(w.t0)]] + [[k, len(cases[k][0].t0)] for k in labels]
    if row["layout"] != layout or len(raw) != sum(n for _, n in layout) or not np.isfinite(raw).all():
        raise ValueError("Wrong saved prediction layout")
    pred = raw[: len(w.t0)]
    metrics = profile_scores(w, audit["stats"], audit["evaluator_std"], pred)
    if any(row[k] != v for k, v in metrics.items()):
        raise ValueError("Saved profile scores not reproduced")
    if h["report"] is not None:
        mask = np.isfinite(h["report"]).any(axis=2).all(axis=(1, 2))
        row["complete"] = score(
            w.take(mask), pred[mask], audit["stats"], evaluator_std=audit["evaluator_std"]
        )
    start = len(w.t0)
    row["pulses"] = {}
    for key in labels:
        event, base = cases[key]
        saved = raw[start : start + len(event.t0)]
        start += len(event.t0)
        inputs = info.prepare_inputs(event, audit["stats"], cfg, h[key])
        cpu = predict(model, inputs, audit["stats"], cfg["batch_size"], "cpu")
        observed = pulse(event, base, saved)
        reproduced = pulse(event, base, cpu)
        for sd, truth in observed.items():
            other = reproduced[sd]
            if truth["arrival_errors_ms"] != other["arrival_errors_ms"]:
                raise ValueError("Changed event timing")
            np.testing.assert_allclose(
                list(truth["peak_errors_eV"].values()),
                list(other["peak_errors_eV"].values()),
                atol=0.05,
                rtol=0,
            )
        row["pulses"][key] = observed
        if key == "sustained":
            row[key] = score(event, cpu, audit["stats"], evaluator_std=audit["evaluator_std"])
    return row


def references(plan, data):
    source = ref.PRIVATE / "peer/campaign"
    ref.verify_inputs("past", source)
    ready = ref.read(ref.PRIVATE / "past.ready")
    if any(digest(ref.PUBLIC / k) != v for k, v in ready.items()):
        raise ValueError("Changed reference results")
    results = ref.read(ref.PUBLIC / "03-scores.json")
    _, past = ref.settings()
    replay = ref.campaign.settings(Path(plan["reference"]))
    rows = {}
    for protocol in plan["stages"]["actuator"]["reference_future"]:
        for model in plan["stages"]["actuator"]["architectures"]:
            key = model if protocol == "replay" else "past" + model
            trial = past[key] if key in past else ref.campaign.trial_config(replay, key)
            group = rows[protocol + model] = []
            for seed in plan["seeds"]:
                row = ref.fit(key, seed, trial, data, source)
                i = results["seeds"].index(seed)
                for k in ("checkpoint_sha256", "prediction_sha256"):
                    if row[k] != results["models"][key][k][i]:
                        raise ValueError("Changed archived fit")
                group.append(row)
            print("Verified reference", key, flush=True)
    return rows


def summary(rows, pairs, stage):
    stats = {}
    for name, group in rows.items():
        item = stats[name] = ref.summarize(group, None, None)
        # Reused endpoints record entries checked; new fits record windows. Keep units distinct.
        if group[0].get("checked_windows"):
            item["fitted_invariance_windows"] = item.pop("fitted_mask_checks")
    tables = ref.compare(rows, pairs)
    if stage == "memory":
        maps = {name: [r["complete"]["per_shot"] for r in grp] for name, grp in rows.items()}
        tables["complete"] = {"-".join(pair): ref.comparison(pair, maps) for pair in pairs}
        for name, group in maps.items():
            by_seed = [np.mean(list(g.values())) for g in group]
            stats[name]["complete"] = {
                "shots": len(group[0]),
                "by_seed": by_seed,
                "mean": np.mean(by_seed),
                "sd": np.std(by_seed, ddof=1),
            }
    return stats, tables


def main(stage, *, reference_only=False):
    torch.set_num_threads(5)
    root = gpu.BASE / stage
    plan, configs = info.arms(stage)
    if not reference_only:
        spec, ledger = check_stage(stage, root)
    elif stage != "actuator":
        raise ValueError("Memory has no reused endpoints")
    if (
        plan["bootstrap"] != ref.PLAN["contrasts"]["bootstrap"]
        or plan["minimum_joint_arrivals"] != ref.CFG["min_shots"]
    ):
        raise ValueError("Changed statistical protocol")
    audit, train, selection, report, cases = load_data()
    del train
    data = audit, selection, report, cases
    rows = references(plan, data) if stage == "actuator" else {}
    if reference_only:
        return
    windows = {"selection": selection, "report": report, **{k: v[0] for k, v in cases.items()}}
    h = {k: info.load_history(k, w) if stage == "memory" else None for k, w in windows.items()}
    for name, cfg in configs.items():
        rows[name] = [
            screen_fit(root / "campaign" / f"{name}-{s}", cfg, s, data, h) for s in plan["seeds"]
        ]
        print("Verified", name, len(rows[name]), flush=True)
    pairs = contrasts(stage, plan)
    stats, tables = summary(rows, pairs, stage)
    profile = ref.read(root / "campaign/profile.json")["profiles"]
    for name in configs:
        stats[name].update(
            profile=profile[name], ledger_seconds=[ledger[f"{name}-{s}"] for s in plan["seeds"]]
        )
    prefix = "06" if stage == "actuator" else "07"
    atomic_json(
        root / "per-shot.json",
        {
            m: [
                {k: r[k]["per_shot"] for k in ("report", "observed", "sustained", "complete") if k in r}
                for r in group
            ]
            for m, group in rows.items()
        },
    )
    atomic_json(
        PUBLIC / f"{prefix}-curves.json",
        {m: {str(s): r["curve"] for s, r in zip(plan["seeds"], rows[m], strict=True)} for m in configs},
    )
    atomic_json(
        PUBLIC / f"{prefix}-scores.json",
        {
            "stage": stage,
            "seeds": plan["seeds"],
            "stage_seconds": sum(ledger.values()),
            "software": spec["software"],
            "campaign_sha256": digest(root / "campaign/campaign.json"),
            "models": stats,
            "paired": tables,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=gpu.STAGES)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    main(args.stage, reference_only=args.reference_only)
