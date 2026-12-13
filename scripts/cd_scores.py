"""Offline C2/D2 verification. No launch, fitting, model selection or test data entry."""

import argparse
import math
import os

import cd_data
import cd_fit
import cd_plan as cp
import cd_smoke
import followup_scores as ref
import m_fit as fit
import m_profile as p
import m_scores as old
import numpy as np
import scw_cd as sc
import torch
from screen_scores import pulse

from tokop.cli.budget import atomic_json
from tokop.data.full import load_data
from tokop.data.source import digest
from tokop.metrics.campaign import profile_scores
from tokop.metrics.scores import score

CUTS = ("complete", "before_cut", "at_or_after_cut")


def verify_plan(base, final):
    path = base / "plan.json"
    spec = p.b.read(path)
    sha = digest(path)
    plan = spec["plan"]
    leases = sc.book()
    prior = sc.charge([r for r in leases if r["run"] != base.name])
    if (
        spec["fingerprint"] != sc.fingerprint()
        or spec["run"] != base.name
        or plan != cp.admit(spec["profiles"], prior)
        or sc.charge(leases) > sc.TOTAL
        or (
            final
            and (
                any("elapsed" not in r for r in leases) or (base / "complete").read_text().strip() != sha
            )
        )
    ):
        raise ValueError("Invalid training plan, accounting or completion")
    mapping = {}
    for i in cp.NODES:
        root = base / f"train{i}" / "campaign"
        probe = base / f"probe{i}" / "campaign"
        node = str(i)
        keys = plan["shards"][node]
        row = sc.lease(base.name, i)
        if (
            p.b.read(probe / "profile.json") != {k: spec["profiles"][k] for k in cp.probe_arms(i)}
            or p.b.read(probe / "campaign.json") != spec["fingerprint"]
            or row["keys"] != keys
            or row["reserved"] != plan["seconds"][node]
            or sc.charge([row]) > row["reserved"]
            or p.b.read(root / "campaign.json") != {"fingerprint": sha, "node": i, "keys": keys}
        ):
            raise ValueError("Invalid profile or shard")
        ledger = p.b.read(root / "budget.json")
        if (
            not ledger.keys() <= set(keys) | {"setup"}
            or any(not 0 <= v <= plan["fits"].get(k, cp.SETUP) for k, v in ledger.items())
            or (
                final
                and (
                    (base / f"m{i}" / "complete").read_text().strip() != sha
                    or ledger.keys() != set(keys) | {"setup"}
                    or sum(ledger.values()) + sum(p.b.read(probe / "budget.json").values())
                    > row["elapsed"]
                )
            )
        ):
            raise ValueError("Invalid worker ledger")
        for key in keys:
            mapping[key] = (root / key, cp.metadata(spec, key, sha), ledger.get(key))
    if set(mapping) != cp.GRID:
        raise ValueError("Missing assignment")
    return spec, mapping


@torch.no_grad()
def routing(path, model, report, audit, w, pred, row):
    saved = torch.load(path / "panel.pt", map_location="cpu", weights_only=True)["routes"]
    n = len(report)
    trained = cp.cd.ORDER.index(int(model.name[-1]))
    for key in cp.cd.Diagnostics._fields:
        v = saved[key]
        spatial = key in ("shell", "physical", "confined")
        if (
            v.shape != ((n, 120) if spatial else (n,))
            or not v.isfinite().all()
            or (spatial and v.dtype != torch.bool)
        ):
            raise ValueError("Invalid routing evidence")
    expected = report.inputs.calibrated[:, None].expand(n, 120) & (trained >= 3)
    shell = saved["shell"]
    used = shell.any(1)
    if (
        not torch.equal(saved["physical"], expected)
        or (shell & ~(saved["confined"] & expected)).any()
        or (trained < 4 and used.any())
        or row["shell_windows"] != int(used.sum())
        or saved["defect"].max() > 1e-4
        or float(saved["defect"].max()) != row["max_defect"]
        or not ((saved["limited"] >= 0) & (saved["limited"] <= 1)).all()
    ):
        raise ValueError("Physical coverage mismatch")
    # Include routed windows, not just an arbitrary prefix of the report.
    ix = torch.cat((torch.arange(16), used.nonzero().flatten()[:16]))
    out = model(*report.inputs.take(ix))
    for k in ("physical", "confined", "shell"):
        if not torch.equal(getattr(out.diagnostics, k), saved[k][ix]):
            raise ValueError("CPU route differs from GPU")
    replay = old.replay(model, report.inputs.take(ix), audit["stats"])
    err = float(np.max(np.abs(pred[ix.numpy()] - replay) / np.asarray(audit["evaluator_std"])))
    if err > 1e-4 or not math.isfinite(err):
        raise ValueError("Route replay discrepancy")
    result = {
        "confined_sites": int(saved["confined"].sum()),
        "physical_sites": int(expected.sum()),
        "shell_sites": int(shell.sum()),
        "sites": shell.numel(),
        "shell_windows": int(used.sum()),
        "limited_fraction": float(saved["limited"][used].mean()) if used.any() else None,
        "max_defect": row["max_defect"],
        "max_replay_std": err,
    }
    if trained >= 4:
        for label, subset in (("routed", used.numpy()), ("fallback", ~used.numpy())):
            if subset.any():
                values = score(
                    w.take(subset), pred[subset], audit["stats"], evaluator_std=audit["evaluator_std"]
                )
                result[label] = {
                    "windows": int(subset.sum()),
                    "shots": len(values["per_shot"]),
                    "nrmse": values["nrmse"],
                }
    return result


def check_one(entry, audit, windows, data, cases, complete, decoder):
    path, meta, elapsed = entry
    row = fit.verified(path, meta)
    model, best = cd_fit.load_best(path, meta, "cpu", decoder, audit["stats"])
    if (
        best != row["epoch"]
        or row["checked_windows"] != min(32, meta["training"]["microbatch"])
        or elapsed is None
        or not 0 < elapsed <= cp.PER_FIT
    ):
        raise ValueError("Wrong fit identity, checks or ledger")
    curve = old.resume_check(path, meta, row, model)
    if sum(r["train_seconds"] + r["selection_seconds"] for r in curve) > elapsed:
        raise ValueError("Missing fit time")
    row.update(
        curve=curve,
        fitted_mask_check=row["checked_windows"],
        panel_sha256=old.panel_check(path, data["report"], model),
        elapsed=elapsed,
    )
    cd_smoke.invariants(model, data["selection"].inputs.take(slice(0, 32)))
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
    earlier = w.target_t[:, 0, 0] - w.t0 < -1e-8
    if earlier.sum() != 3897 or len(earlier) != 12570:
        raise ValueError("Unexpected cut alignment")
    for label, subset in (
        ("complete", complete),
        ("before_cut", earlier),
        ("at_or_after_cut", ~earlier),
    ):
        row[label] = score(
            w.take(subset), pred[subset], audit["stats"], evaluator_std=audit["evaluator_std"]
        )
        row[label]["windows"] = int(subset.sum())
    row["routing"] = routing(path, model, data["report"], audit, w, pred, row)
    row["pulses"] = {}
    start = len(pred)
    error = 0.0
    for k in labels[1:]:
        event, history = cases[k]
        out = raw[start : start + len(event.t0)]
        start += len(out)
        fresh = old.replay(model, data[k].inputs, audit["stats"])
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


def pairs(stages):
    if tuple(stages) != cp.cd.ORDER[: len(stages)] or not stages:
        raise ValueError("Nonconsecutive stages")
    previous = ("D1", "C1")
    out = []
    for stage in stages:
        d, c = (f"{a}2.{stage}" for a in "DC")
        out.extend(((d, c), (c, previous[1]), (d, previous[0]), (d, c, *previous)))
        previous = (d, c)
    return out


def summary(spec, sha, rows, stages):
    comparisons = pairs(stages)
    expected = {name for pair in comparisons for name in pair}
    if set(rows) != expected or ref.PLAN["contrasts"]["bootstrap"] != {"seed": 17, "repeats": 10000}:
        raise ValueError("Incomplete contrast")
    models = {}
    for name, group in rows.items():
        prev = name in ("C1", "D1")
        key = name[0] + "-P" if prev else name
        if [(r["meta"]["name"], r["meta"]["seed"]) for r in group] != [(key, s) for s in cp.SEEDS]:
            raise ValueError("Unmatched fit order")
        prof = (p.b.read(p.ROOT / "profile.json") if prev else spec["profiles"])[key]
        info = {
            k: prof[k]
            for k in (
                "parameters",
                "microbatch",
                "median_s",
                "p95_s",
                "peak_allocated_bytes",
                "validation_s",
            )
        }
        model = ref.summarize(group, info, [r["elapsed"] for r in group])
        model["auxiliary_sha256"] = [r["auxiliary_sha256"] for r in group]
        model["max_event_replay_std"] = max(r["max_replay_std"] for r in group)
        model["isolated_peak_eV"] = [r["pulses"]["isolated"]["3sd"]["peak_mae_eV"] for r in group]
        model["windows_per_s"] = 56410 * sum(model["epochs"]) / model["training_seconds"]
        if not prev:
            model["routing"] = [r["routing"] for r in group]
        models[name] = model
    for j in range(len(cp.SEEDS)):
        if len({g[j]["panel_sha256"] for g in rows.values()}) != 1:
            raise ValueError("Inconsistent corruption masks")
    paired = ref.compare(rows, comparisons)
    for metric in CUTS:
        maps = {}
        for name, group in rows.items():
            maps[name] = [r[metric]["per_shot"] for r in group]
            values = [r[metric]["nrmse"] for r in group]
            models[name][metric] = {
                "shots": len(maps[name][0]),
                "windows": group[0][metric]["windows"],
                "by_seed": values,
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
            }
        paired[metric] = {"-".join(pair): ref.comparison(pair, maps) for pair in comparisons}
    for table in paired.values():
        for item in table.values():
            if "delta_by_seed" in item:
                d = np.asarray(item["delta_by_seed"])
                direction = old.primary(item)
                item.update(
                    negative_seeds=int((d < 0).sum()),
                    positive_seeds=int((d > 0).sum()),
                    delta_sd=float(d.std(ddof=1)),
                    support={"D": "negative", "C": "positive", "unresolved": "unresolved"}[direction],
                )
    return {
        "plan_sha256": sha,
        "seeds": list(cp.SEEDS),
        "stages": list(stages),
        "epochs": spec["plan"]["epochs"],
        "models": models,
        "paired": paired,
    }


def reference(audit, windows, data, cases, complete):
    keys = old.verify_plan(final=True)
    public = p.b.read(p.PUBLIC / "M-1-scores.json")["models"]
    rows = {"C1": [], "D1": []}
    for arm in "CD":
        for i, seed in enumerate(cp.SEEDS):
            r = old.check_one(keys[f"{arm}-P-{seed}"], audit, windows, data, cases, complete)
            if r["report"]["nrmse"] != public[arm]["report"]["by_seed"][i]:
                raise ValueError("M-1 baseline discrepancy")
            print("Reverified", arm, seed, r["report"]["nrmse"], flush=True)
            rows[arm + "1"].append(r)
    return rows


def datasets():
    audit, train, selection, report, cases = load_data()
    del train
    windows = {"selection": selection, "report": report, **{k: v[0] for k, v in cases.items()}}
    stats = p.b.training_stats()
    data = {name: p.b.load(w, name, audit["stats"], stats, "cpu") for name, w in windows.items()}
    complete = data["report"].inputs.profiles.isfinite().any(2).all((1, 2)).numpy()
    if complete.sum() != 8646:
        raise ValueError("Full-history support changed")
    return audit, windows, data, cases, complete


def run(base, through):
    torch.set_num_threads(5)
    stages = cp.cd.ORDER[: cp.cd.ORDER.index(through) + 1]
    final = stages == cp.cd.ORDER
    spec, entries = verify_plan(base, final)
    payload = datasets()
    rows = reference(*payload)
    _, windows, data, _, _ = payload
    cd_data.attach(data, windows)
    decoder = p.b.objective(p.b.training_stats(), "cpu")
    for step in stages:
        for arm in "CD":
            name = f"{arm}2.{step}"
            rows[name] = []
            for seed in cp.SEEDS:
                key = f"{name}-{seed}"
                r = check_one(entries[key], *payload, decoder)
                rows[name].append(r)
                print(
                    "Verified",
                    key,
                    r["report"]["nrmse"],
                    "shell windows",
                    r["shell_windows"],
                    flush=True,
                )
    sha = digest(base / "plan.json")
    result = summary(spec, sha, rows, stages)
    if final:
        result["allocation_seconds"] = sc.charge(sc.book())
    out = base / f"verified-through-{through}.json"
    atomic_json(out, rows)
    atomic_json(base / f"scores-through-{through}.json", result)
    print("Verified", out, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=cp.cd.ORDER, default=5)
    args = parser.parse_args()
    (path,) = cp.BASE.glob("[0-9]*/plan.json")
    run(path.parent, args.through)
