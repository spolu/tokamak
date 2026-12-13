"""Independently verify and score returned M-1 artifacts. No training or test-stage entry."""

import argparse
import hashlib
import math
import os

import followup_scores as ref
import m_budget as budget
import m_fit as fit
import m_profile as p
import m_shard as shard
import numpy as np
import torch
from screen_scores import pulse

from tokop.cli.budget import atomic_json
from tokop.data.full import load_data
from tokop.data.source import digest
from tokop.data.windows import PROFILES, normalization
from tokop.metrics.campaign import profile_scores
from tokop.metrics.scores import score

ROOT = p.BASE / "training"
PLAN = ROOT / "plan.json"
PAIRS = [("D", "C"), ("C", "A"), ("C", "B"), ("B", "A")]


def verify_plan(final):
    spec = p.b.read(PLAN)
    fingerprint = digest(PLAN)
    plan = spec["assignment"]
    profile = p.ROOT / "profile.json"
    cfg = p.ROOT / "campaign.json"
    if (
        digest(profile) != spec["profile_sha256"]
        or digest(cfg) != spec["configuration_sha256"]
        or p.b.read(cfg)["software"] != p.software()
    ):
        raise ValueError("Wrong profile or source")
    for path, cert in p.SUMMARIES.items():
        if digest(path) != digest(cert) or digest(path) != p.b.read(cfg)["payload"][path.parent.name]:
            raise ValueError("Changed payload")
    profiles = p.b.read(profile)
    if plan != shard.assignment(profiles, plan["review"]["used_seconds"], len(spec["nodes"]), 900):
        raise ValueError("Wrong admission")
    book = budget.ledger()
    if budget.charged(book) > budget.TOTAL:
        raise ValueError("Aggregate limit")
    if final and (
        (ROOT / "complete").read_text().strip() != fingerprint
        or any("elapsed" not in r for r in book["leases"])
    ):
        raise ValueError("Unverified completion")
    mapping = {}
    for i, keys in enumerate(plan["shards"], 1):
        root = ROOT / f"node{i}" / "campaign"
        if p.b.read(root / "campaign.json") != {"fingerprint": fingerprint, "keys": keys, "node": i}:
            raise ValueError("Changed shard")
        (lease,) = [
            r for r in book["leases"] if r["phase"] == "fit" and r["node"] == spec["nodes"][i - 1]
        ]
        ledger = p.b.read(root / "budget.json")
        if (
            lease["keys"] != keys
            or lease["reserved"] != plan["seconds"][i - 1]
            or sum(ledger.values()) > lease["reserved"]
            or not set(ledger) <= set(keys) | {"setup"}
        ):
            raise ValueError("Changed accounting")
        if final and (
            (root.parent / "complete").read_text().strip() != fingerprint
            or set(ledger) != set(keys) | {"setup"}
            or sum(ledger.values()) > lease["elapsed"]
        ):
            raise ValueError("Incomplete shard")
        for key in keys:
            mapping[key] = (
                root / key,
                shard.metadata(plan, profiles, key, fingerprint),
                ledger.get(key),
            )
    if set(mapping) != {k for k in budget.KEYS if "-P-" in k}:
        raise ValueError("Incomplete P plan")
    return mapping


def resume_check(path, meta, row, model):
    state = torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
    curve = p.b.read(path / "curve.json")
    if (
        state["meta"] != meta
        or state["curve"] != curve
        or state["best_epoch"] != row["epoch"]
        or not state["optimizer"]["state"]
        or not all(
            r["updates"] == 221 and len(r["terms"]) == 3 and np.isfinite(r["terms"]).all() for r in curve
        )
    ):
        raise ValueError("Restart state mismatch")
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, state["best_weights"][k], rtol=0, atol=0)
        if not torch.isfinite(state["weights"][k]).all():
            raise ValueError("Invalid latest weights")
    return curve


def panel_check(path, report):
    aux = torch.load(path / "panel.pt", map_location="cpu", weights_only=True)
    identity = hashlib.sha256()
    n = len(report)
    for k, shape, x, out in (
        ("profile_mask", (n, 10, 120, 1), report.inputs.profiles, "profiles"),
        ("sensor_mask", (n, 10, 115), report.inputs.sensors, "sensors"),
    ):
        m = aux[k]
        if (
            m.dtype != torch.bool
            or tuple(m.shape) != shape
            or aux[out].shape != (int((m & x.isfinite()).sum()),)
        ):
            raise ValueError("Incorrect eviction support")
        identity.update(m.numpy().tobytes())
    if aux["field_codes"].shape != (n, 10, 259) or any(
        not torch.isfinite(aux[k]).all() for k in ("profiles", "sensors", "field_codes")
    ):
        raise ValueError("Invalid panel outputs")
    return identity.hexdigest()


@torch.no_grad()
def replay(model, inputs, stats):
    x = torch.cat(
        [model(*inputs.take(slice(i, i + 16))).forecast for i in range(0, len(inputs.profiles), 16)]
    )
    mean, std = normalization(stats, PROFILES)
    return x.numpy() * std + mean


def check_one(entry, audit, windows, data, cases, complete):
    path, meta, elapsed = entry
    row = fit.verified(path, meta)
    model, best = fit.load_best(path, meta, "cpu")
    if (
        best != row["epoch"]
        or row["checked_windows"] != 32
        or elapsed is None
        or not 0 < elapsed <= budget.PER_FIT
    ):
        raise ValueError("Wrong fit identity, checks or ledger")
    curve = resume_check(path, meta, row, model)
    if sum(r["train_seconds"] + r["selection_seconds"] for r in curve) > elapsed:
        raise ValueError("Missing fit time")
    row.update(
        curve=curve,
        fitted_mask_check=32,
        panel_sha256=panel_check(path, data["report"]),
        elapsed=elapsed,
    )
    p.smoke.invariants(model, data["selection"].inputs.take(slice(0, 32)))
    labels = ("report", "isolated", "sustained")
    layout = [[k, len(data[k])] for k in labels]
    raw = np.load(path / "pred.npy", mmap_mode="r", allow_pickle=False)
    if (
        row["layout"] != layout
        or raw.shape != (sum(n for _, n in layout), 10, 120, 2)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Wrong output layout")
    w = windows["report"]
    pred = raw[: len(w.t0)]
    metrics = profile_scores(w, audit["stats"], audit["evaluator_std"], pred)
    if any(row[k] != v for k, v in metrics.items()):
        raise ValueError("Profile scores not reproduced")
    row["complete"] = score(
        w.take(complete), pred[complete], audit["stats"], evaluator_std=audit["evaluator_std"]
    )
    row["pulses"] = {}
    start = len(pred)
    error = 0.0
    for k in labels[1:]:
        event, history = cases[k]
        out = raw[start : start + len(event.t0)]
        start += len(out)
        fresh = replay(model, data[k].inputs, audit["stats"])
        error = max(error, float(np.max(abs(out - fresh) / np.asarray(audit["evaluator_std"]))))
        observed = pulse(event, history, out)
        check = pulse(event, history, fresh)
        for sd, truth in observed.items():
            if truth["arrival_errors_ms"] != check[sd]["arrival_errors_ms"]:
                raise ValueError("Event timing changed")
            np.testing.assert_allclose(
                list(truth["peak_errors_eV"].values()),
                list(check[sd]["peak_errors_eV"].values()),
                atol=0.05,
                rtol=0,
            )
        row["pulses"][k] = observed
        if k == "sustained":
            row[k] = score(event, out, audit["stats"], evaluator_std=audit["evaluator_std"])
    if not math.isfinite(error) or error > 1e-4:
        raise ValueError("Event replay discrepancy")
    row["max_replay_std"] = error
    return row


def verify(seeds):
    torch.set_num_threads(5)
    mapping = verify_plan(final=len(seeds) == 5)
    audit, train, selection, report, cases = load_data()
    del train
    windows = {"selection": selection, "report": report, **{k: v[0] for k, v in cases.items()}}
    stats = p.b.training_stats()
    data = {name: p.b.load(w, name, audit["stats"], stats, "cpu") for name, w in windows.items()}
    complete = data["report"].inputs.profiles.isfinite().any(2).all((1, 2)).numpy()
    if complete.sum() != 8646:
        raise ValueError("Full-history support changed")
    rows = {k: [] for k in "ABCD"}
    for seed in seeds:
        for arm, group in rows.items():
            key = f"{arm}-P-{seed}"
            r = check_one(mapping[key], audit, windows, data, cases, complete)
            group.append(r)
            print(
                "Verified",
                key,
                "epochs",
                len(r["curve"]),
                "best",
                r["epoch"],
                "NRMSE",
                r["report"]["nrmse"],
                "event max",
                r["max_replay_std"],
                flush=True,
            )
        if len({g[-1]["panel_sha256"] for g in rows.values()}) != 1:
            raise ValueError("Unmatched seed panel")
    return rows


def summary(rows):
    n = len(rows["A"])
    if n != 5 or any(len(group) != n for group in rows.values()):
        raise ValueError("Five matched seeds required")
    models = {
        name: ref.summarize(group, None, [r["elapsed"] for r in group]) for name, group in rows.items()
    }
    paired = ref.compare(rows, PAIRS)
    maps = {}
    for name, group in rows.items():
        complete = [r["complete"]["nrmse"] for r in group]
        item = models[name]
        item["complete"] = {
            "shots": len(group[0]["complete"]["per_shot"]),
            "by_seed": complete,
            "mean": float(np.mean(complete)),
            "sd": float(np.std(complete, ddof=1)),
        }
        item["max_event_replay_std"] = max(r["max_replay_std"] for r in group)
        item["isolated_peak_eV"] = [r["pulses"]["isolated"]["3sd"]["peak_mae_eV"] for r in group]
        maps[name] = [r["complete"]["per_shot"] for r in group]
    paired["complete"] = {"-".join(pair): ref.comparison(pair, maps) for pair in PAIRS}
    return {
        "seeds": list(range(17, 22)),
        "plan_sha256": digest(PLAN),
        "models": models,
        "paired": paired,
        "aggregate_seconds": budget.charged(budget.ledger()),
    }


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-seed", type=int, choices=range(17, 22))
    args = parser.parse_args()
    seeds = [args.check_seed] if args.check_seed else list(range(17, 22))
    result = verify(seeds)
    if args.check_seed:
        atomic_json(ROOT / f"verified-{args.check_seed}.json", result)
    else:
        atomic_json(ROOT / "verified.json", result)
        atomic_json(p.PUBLIC / "M-1-scores.json", summary(result))
