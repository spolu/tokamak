"""Verified inputs for 08 spatial bases and 10 training-only transfer tests."""

import json
from dataclasses import dataclass
from pathlib import Path

import basis
import information as info
import numpy as np
import regime_data as regimes
import torch
import yaml

from tokop.data.full import DATA, REPORT, load_data
from tokop.data.source import digest
from tokop.data.windows import Windows, disjoint
from tokop.metrics.scores import baseline, score

BASE = Path("artifacts/runs/next")
AUDIT = REPORT / "audit.json"
SPLIT = regimes.PRIVATE / "split.json"
STAGES = ("basis", "regimes")


@dataclass
class Group:
    name: str
    train: Windows
    selection: Windows
    samples: dict[str, Windows]
    audit: dict


def read(path):
    return json.loads(path.read_text())


def arms(stage):
    plan = yaml.safe_load(basis.PLAN.read_text())
    if (
        stage not in STAGES
        or plan["seeds"] != list(range(17, 22))
        or plan["protocol"] != "past"
        or plan["frames"] != 1
    ):
        raise ValueError("Wrong screen or input contract")
    checks = read(basis.PUBLIC)
    if checks["script_sha256"] != digest(Path(basis.__file__)) or checks["plan_sha256"] != digest(
        basis.PLAN
    ):
        raise ValueError("Wrong architecture audit")
    if stage == "regimes":
        meta = read(regimes.PUBLIC)
        if (
            tuple(plan[stage]["tasks"]) != regimes.TASKS
            or digest(SPLIT) != meta["split_sha256"]
            or meta["script_sha256"] != digest(Path(regimes.__file__))
            or not all(meta["tasks"][key]["eligible"] for key in regimes.TASKS)
        ):
            raise ValueError("Changed development splits")
        groups = plan[stage]["tasks"]
        names = plan[stage]["models"]
    else:
        groups = [""]
        names = plan[stage]["new"]
    configs = {}
    for group in groups:
        for name in names:
            configs[group + name] = {
                **basis.config(name),
                "experiment": stage,
                "group": group,
                "parameters": checks["models"][name]["parameters"],
            }
    return plan, configs


def partition(train, definition, counts):
    ids = definition["ids"]
    if set(ids) != {"fit", "selection", "excluded", "control", "shift"}:
        raise ValueError("Missing partition")
    disjoint(*ids.values())
    if set().union(*ids.values()) != set(train.shot_id):
        raise ValueError("Wrong shot cohort")
    windows = {}
    for key, shots in ids.items():
        if len(set(shots)) != counts[key] or len(shots) != counts[key]:
            raise ValueError("Unexpected group size")
        if key == "excluded":
            continue
        w = train.take(np.isin(train.shot_id, shots))
        np.testing.assert_array_equal(w.shot_id, np.repeat(shots, regimes.WINDOWS))
        windows[key] = w
    moments = regimes.moments(vars(windows["fit"]), ids["fit"])
    for k, row in moments.items():
        stats = definition["stats"][k]
        if stats["count"] != row["count"]:
            raise ValueError("Wrong normalizer support")
        for field in ("mean", "std"):
            np.testing.assert_allclose(stats[field], row[field], rtol=1e-12, atol=0.0)
    return windows


def groups(stage):
    if stage == "basis":
        audit, train, selection, report, _ = load_data()
        yield Group("", train, selection, {"report": report}, audit)
        return
    if stage != "regimes":
        raise ValueError(stage)
    # Do not open the validation store in a training-only comparison.
    audit = read(AUDIT)
    meta = read(regimes.PUBLIC)
    path = DATA / "train.npz"
    if (
        digest(DATA / "manifest.json") != audit["manifest_sha256"]
        or not digest(path) == meta["train_sha256"] == audit["sha256"]["train.npz"]
        or digest(SPLIT) != meta["split_sha256"]
    ):
        raise ValueError("Wrong regime source")
    train = Windows.load(path)
    np.testing.assert_array_equal(
        train.shot_id, np.repeat(read(DATA / "manifest.json")["train"], regimes.WINDOWS)
    )
    splits = read(SPLIT)
    for task in regimes.TASKS:
        definition = splits[task]
        windows = partition(train, definition, meta["tasks"][task]["shots"])
        sub = {
            "manifest_sha256": meta["split_sha256"],
            "stats": definition["stats"],
            "evaluator_std": audit["evaluator_std"],
        }
        yield Group(
            task,
            windows["fit"],
            windows["selection"],
            {k: windows[k] for k in ("control", "shift")},
            sub,
        )
        del windows


def persistence(group):
    stats = group.audit["stats"]
    result = {}
    for key, w in group.samples.items():
        row = score(
            w, baseline(w, stats, "persistence"), stats, evaluator_std=group.audit["evaluator_std"]
        )
        if not np.isfinite(row["nrmse"]) or len(row["per_shot"]) != len(set(w.shot_id)):
            raise ValueError("Incomplete persistence")
        result[key] = row["nrmse"]
    return result


def preflight(stage):
    torch.set_num_threads(4)
    plan, configs = arms(stage)
    seen = set()
    for group in groups(stage):
        stats = group.audit["stats"]
        print(
            stage,
            group.name or "full",
            len(group.train.t0),
            "training windows; persistence",
            persistence(group),
            flush=True,
        )
        for label, cfg in configs.items():
            if cfg["group"] != group.name:
                continue
            model = basis.build(cfg["kind"], plan["seeds"][0], cfg["architecture"])
            if sum(p.numel() for p in model.parameters()) != cfg["parameters"]:
                raise ValueError("Wrong mixer")
            for w in (group.train, group.selection, *group.samples.values()):
                sample = w.take(slice(0, 32))
                x = info.invariant(sample, stats, cfg, model=model)
                if not all(torch.isfinite(t).all() for t in x):
                    raise ValueError("Nonfinite inputs")
            seen.add(label)
    if seen != configs.keys():
        raise ValueError("Omitted model or split")
    print("Preflight passed", stage, sorted(seen), flush=True)


if __name__ == "__main__":
    for kind in STAGES:
        preflight(kind)
