"""Recheck immutable fits, then use a common set of shots for each paired contrast."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from followup_gpu import check_past, settings
from radial_response import CFG, PLAN, PRIVATE, PUBLIC, SEEDS

from tokop.cli import campaign
from tokop.data.full import REPORT, ROOT, load_data
from tokop.data.source import digest
from tokop.metrics.campaign import profile_scores
from tokop.metrics.pulses import band, outcomes
from tokop.metrics.scores import paired, score
from tokop.run import inputs, load_model, predict, save_json

ORIGINAL = ROOT / "campaign"
NEW = PRIVATE / "campaign"


def read(path):
    return json.loads(path.read_text())


def verify_inputs(stage, source=NEW):
    if source != NEW and (
        stage != "past" or digest(source / "campaign.json") != digest(NEW / "campaign.json")
    ):
        raise ValueError("Peer must match the primary campaign and only supply the past stage")
    replay = read(ORIGINAL / "campaign.json")
    new = read(source / "campaign.json")
    audit = digest(REPORT / "audit.json")
    old = read(PUBLIC / "reference.json")
    assert old["summary_sha256"] == digest(ORIGINAL / "summary.json")
    assert max([*old["parity"].values(), *old["fits"].values()]) < 1e-8
    assert len(old["fits"]) == 60 and read(ORIGINAL / "summary.json")["seeds"] == SEEDS
    assert replay["audit_sha256"] == new["audit"] == audit and new["plan"] == PLAN
    assert replay["config"] == campaign.settings(Path(PLAN["reference"]))
    h = sha256()
    for path in sorted(Path("src/tokop").rglob("*.py")):
        h.update(path.read_bytes())
    assert replay["source_sha256"] == h.hexdigest() and replay["uv_lock_sha256"] == digest(
        Path("uv.lock")
    )
    h.update(Path("scripts/followup_gpu.py").read_bytes())
    h.update(Path("uv.lock").read_bytes())
    assert new["software"] == h.hexdigest()
    for key in ("gpu", "torch", "cuda", "precision", "cudnn_benchmark"):
        assert replay[key] == new[key], key
    assert f"Stage finished {stage}" in (source.parent / "campaign.log").read_text().splitlines()


def contrasts(stage):
    if stage == "A":
        return [
            ("fno12", "local"),
            *[(a, b) for a, controls in PLAN["contrasts"]["capacity"].items() for b in controls],
            ("dilated91", "stencil91"),
            ("stencil91", "local"),
        ]
    within = list(PLAN["contrasts"]["past"].items())
    fourier = [(name, "local") for name in ("fno12", "wide24")]
    past = [("past" + name, "pastlocal") for name, _ in fourier]
    return [*within, *fourier, *past, *(p + f for p, f in zip(past, fourier, strict=True))]


def comparison(labels, maps, *, allow_missing=False):
    """Compute A-B or (A-B)-(C-D). Never difference estimates on different supports."""
    if len(labels) not in (2, 4):
        raise ValueError(labels)
    rows = [maps[name] for name in labels]
    all_sets = [set(scores) for group in rows for scores in group]
    if not allow_missing and any(ids != all_sets[0] for ids in all_sets):
        raise ValueError("Mismatched support")
    ids = sorted(set.intersection(*all_sets))
    if len(ids) < CFG["min_shots"]:
        return {"n_shots": len(ids), "status": "insufficient_joint_arrivals"}
    x = np.array([[[scores[s] for s in ids] for scores in group] for group in rows])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite errors")
    a, b = x[:2] if len(rows) == 2 else (x[0] - x[1], x[2] - x[3])
    means = [dict(zip(ids, k.mean(axis=0).tolist(), strict=True)) for k in (a, b)]
    stat = paired(*means, **PLAN["contrasts"]["bootstrap"])
    worse = len(stat.pop("worse_shots"))
    return {
        **stat,
        "worse": worse,
        "lhs": float(a.mean()),
        "rhs": float(b.mean()),
        "delta_by_seed": (a - b).mean(axis=1).tolist(),
    }


def sustained(row, model, cfg, w, history, audit):
    # Frozen inputs. Only the scorer sees the target masks and six-frame baseline.
    raw = predict(model, inputs(w, audit["stats"], cfg), audit["stats"], 256, "cpu")
    scores = score(w, raw, audit["stats"], evaluator_std=audit["evaluator_std"])
    forecast = band(np.where(w.target_mask[..., 0], raw[..., 0], np.nan), w.channel_coords[0], CFG)
    truth = band(w.target_y[..., 0], w.channel_coords[0], CFG)
    for sd in (2, 3, 4):
        ref = row["pulses"]["sustained"][f"{sd}sd"]
        p, peak, _ = outcomes(forecast, history, sd, CFG)
        t, actual, _ = outcomes(truth, history, sd, CFG)
        arrival = {
            str(s): 5 * abs(int(i) - int(j))
            for s, i, j in zip(w.shot_id, p, t, strict=True)
            if i >= 0 and j >= 0
        }
        if arrival != ref["arrival_errors_ms"]:
            raise ValueError("CPU/CUDA timing changed")
        np.testing.assert_allclose(
            abs(peak - actual), [ref["peak_errors_eV"][str(s)] for s in w.shot_id], atol=0.05, rtol=0
        )
    return scores


def fit(name, seed, trial, data, source=NEW):
    audit, selection, report, cases = data
    path = (source if name in PLAN["arms"] else ORIGINAL) / f"{name}-{seed}"
    row = read(path / "scores.json")
    curve = read(path / "curve.json")
    for file, field in [("best.pt", "checkpoint_sha256"), ("pred.npy", "prediction_sha256")]:
        if digest(path / file) != row[field]:
            raise ValueError(f"{path}: changed {file}")
    model, ck = load_model(path / "best.pt", "cpu")
    cfg = ck["config"]
    assert (ck["model"], cfg) == trial and ck["seed"] == seed and ck["stats"] == audit["stats"]
    assert ck["cohort"]["selection_ids"] == audit["selection_ids"]
    assert ck["cohort"]["manifest_sha256"] == audit["manifest_sha256"]
    assert ck["epoch"] == row["epoch"] == min(curve, key=lambda e: e["selection_nrmse"])["epoch"]
    assert campaign.finished(curve, ck["epoch"], cfg)
    if name in PLAN["arms"]:
        y = np.load(path / "pred.npy", mmap_mode="r")
        check = profile_scores(report, audit["stats"], audit["evaluator_std"], y)
        if any(row[key] != check[key] for key in check):
            raise ValueError(f"{name}-{seed}: saved predictions disagree with scores")
    if cfg["protocol"] == "command_only":
        row["fitted_mask_check"] = check_past(
            selection.take(slice(0, 32)), audit["stats"], cfg, model, "cpu"
        )
    row["sustained"] = sustained(row, model, cfg, *cases["sustained"], audit)
    row["curve"] = curve
    return row


def summarize(rows, profile, seconds):
    def stats(x):
        return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "by_seed": x}

    result = {
        "profile": profile,
        "ledger_seconds": seconds,
        "training_seconds": sum(e["train_seconds"] for r in rows for e in r["curve"]),
        "epochs": [len(r["curve"]) for r in rows],
        "best": [r["epoch"] for r in rows],
        "updates": [len(r["curve"]) * 221 for r in rows],
        "fitted_mask_checks": [r["fitted_mask_check"] for r in rows if "fitted_mask_check" in r],
        "checkpoint_sha256": [r["checkpoint_sha256"] for r in rows],
        "prediction_sha256": [r["prediction_sha256"] for r in rows],
    }
    for metric in ("report", "observed", "sustained"):
        result[metric] = stats([r[metric]["nrmse"] for r in rows])
        result[metric]["shots"] = len(rows[0][metric]["per_shot"])
    for metric in ("by_lead", "change"):
        counts = rows[0]["slices"][metric]["valid"]
        assert all(r["slices"][metric]["valid"] == counts for r in rows)
        result[metric] = {
            "valid": counts,
            "rmse": np.mean([r["slices"][metric]["rmse"] for r in rows], axis=0).tolist(),
        }
    result["peak_eV"] = stats([r["pulses"]["sustained"]["3sd"]["peak_mae_eV"] for r in rows])
    for sd in (2, 3, 4):
        results = [r["pulses"]["sustained"][f"{sd}sd"] for r in rows]
        result[f"{sd}sd"] = {
            k: float(np.mean([r[k] for r in results]))
            for k in (
                "joint_arrivals",
                "missed",
                "false_arrivals",
                "correct_nonarrivals",
                "peak_bias_eV",
            )
        }
        both = set.intersection(*(set(r["arrival_errors_ms"]) for r in results))
        result[f"{sd}sd"].update(
            common_arrivals=len(both),
            arrival_mae_ms=float(
                np.mean([r["arrival_errors_ms"][s] for r in results for s in sorted(both)])
            )
            if len(both) >= 10
            else None,
        )
    return result


def compare(rows, pairs):
    tables = {}
    for metric in ("report", "observed", "sustained", "peak", "arrival2", "arrival3", "arrival4"):

        def values(row, key=metric):
            if key == "peak":
                return row["pulses"]["sustained"]["3sd"]["peak_errors_eV"]
            if key.startswith("arrival"):
                return row["pulses"]["sustained"][key[-1] + "sd"]["arrival_errors_ms"]
            return row[key]["per_shot"]

        maps = {name: [values(r) for r in group] for name, group in rows.items()}
        tables[metric] = {
            "-".join(pair): comparison(pair, maps, allow_missing=metric.startswith("arrival"))
            for pair in pairs
        }
    return tables


def main(stage, *, peer=False):
    torch.set_num_threads(5)
    source = PRIVATE / "peer/campaign" if peer else NEW
    verify_inputs(stage, source)
    plan, arms = settings()
    trials = campaign.settings(Path(plan["reference"]))
    pairs = contrasts(stage)
    names = list(dict.fromkeys(k for p in pairs for k in p))
    audit, train, selection, report, cases = load_data()
    del train
    data = audit, selection, report, cases
    result = {
        "seeds": SEEDS,
        "stage": stage,
        "models": {},
        "audit_sha256": digest(REPORT / "audit.json"),
        "campaign_sha256": digest(source / "campaign.json"),
        "training_host": "peer" if peer else "primary",
        "original_sha256": digest(ORIGINAL / "campaign.json"),
    }
    rows = {}
    prefix = "01" if stage == "A" else "03"
    for name in names:
        trial = arms[name] if name in arms else campaign.trial_config(trials, name)
        group = rows[name] = [fit(name, seed, trial, data, source) for seed in SEEDS]
        print("Verified", name, len(group), flush=True)
        path, suffix = (source, "-" + stage) if name in arms else (ORIGINAL, "")
        profile = read(path / f"profile{suffix}.json")["profiles"][name]
        used = read(path / f"budget{suffix}.json")
        result["models"][name] = summarize(group, profile, [used[f"{name}-{s}"] for s in SEEDS])
    result["paired"] = compare(rows, pairs)
    result["stage_seconds"] = sum(read(source / f"budget-{stage}.json").values())
    result["observed_windows"] = int(report.profile_x_mask.any((1, 2)).sum())
    save_json(
        PRIVATE / f"{prefix}-per-shot.json",
        {
            m: [{k: r[k]["per_shot"] for k in ("report", "observed", "sustained")} for r in group]
            for m, group in rows.items()
        },
    )
    save_json(
        PUBLIC / f"{prefix}-curves.json",
        {
            m: {str(s): r["curve"] for s, r in zip(SEEDS, group, strict=True)}
            for m, group in rows.items()
        },
    )
    save_json(PUBLIC / f"{prefix}-scores.json", result)
    print("Paired comparisons complete:", prefix, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["A", "past"])
    parser.add_argument(
        "--peer",
        action="store_true",
        help="Use original past-stage timings, ledger and scores from the second H100",
    )
    args = parser.parse_args()
    main(args.stage, peer=args.peer)
