"""Restrict a sealed C2/D2 grid to its first three seeds, without changing optimizer state."""

import argparse
import math
import os
import shutil
import time
from pathlib import Path

import cd_plan as cp
import cd_run as runner
import m_batches as b
import m_fit
import m_profile as p
import torch
from filelock import FileLock

from tokop.cli.budget import atomic_json
from tokop.data.source import digest

SEEDS = (17, 18, 19)
ROOT = cp.BASE / "1797194199"
PARENT = ROOT / "plan.json"
SHA = "9b64204770007c4634dffd8a4b2c20dd565fb6e572cb1ddc8f1646be73eee26d"
BASE = ROOT / "screen3"
PLAN = BASE / "screen.json"
WORKER = Path("scripts/cd_screen.py")
GRID = {f"{a}-{s}" for a in cp.cd.ARMS for s in SEEDS}


def restrict(original):
    """No new fits, moving jobs, changed stopping rules or credit for past work."""
    shards = {k: [key for key in jobs if key in GRID] for k, jobs in original["shards"].items()}
    if (
        original["epochs"] != 26
        or len(shards) != 4
        or {k for jobs in shards.values() for k in jobs} != GRID
        or any(len(jobs) != 9 or jobs[0] != original["shards"][k][0] for k, jobs in shards.items())
    ):
        raise ValueError("Invalid three-seed subset")
    fits = {k: original["fits"][k] for k in sorted(GRID)}
    seconds = {k: cp.SETUP + sum(fits[j] for j in jobs) for k, jobs in shards.items()}
    stages = {
        str(s): original["per_stage_overhead"]
        + sum(fits[f"{a}2.{s}-{seed}"] for a in "CD" for seed in SEEDS)
        for s in cp.cd.ORDER
    }
    if (
        max(stages.values()) > cp.TOTAL
        or max(fits.values()) > cp.PER_FIT
        or sum(stages.values()) != sum(seconds.values())
        or any(seconds[k] >= original["seconds"][k] for k in shards)
    ):
        raise ValueError("Not a strict resource reduction")
    return {"epochs": 26, "shards": shards, "seconds": seconds, "fits": fits, "stage_seconds": stages}


def amended():
    if digest(PARENT) != SHA:
        raise ValueError("Wrong parent plan")
    parent = b.read(PARENT)
    if parent["plan"] != cp.admit(parent["profiles"]):
        raise ValueError("Admission no longer reproducible")
    return {**parent, "plan": restrict(parent["plan"])}


def record(screen, node):
    return {
        "parent": SHA,
        "amendment": digest(PLAN),
        "node": node,
        "keys": screen["plan"]["shards"][str(node)],
    }


def resume(root, node, screen, cut):
    key = screen["plan"]["shards"][str(node)][0]
    if (
        cut["key"] != key
        or not 1 <= cut["epochs"] < 26
        or set(cut["sha256"]) != {"curve.json", "latest.pt", "budget.json", "campaign.json"}
    ):
        raise ValueError("Unexpected transition")
    folder = root / key
    for name, value in cut["sha256"].items():
        src = (folder if name in ("curve.json", "latest.pt") else root) / name
        if digest(src) != value:
            raise ValueError(f"Changed transition {name}")
    checkpoint = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    curve = b.read(folder / "curve.json")
    meta = cp.metadata(screen, key, SHA)
    state = checkpoint["optimizer"]["state"]
    if (
        checkpoint["meta"] != meta
        or curve != checkpoint["curve"]
        or len(curve) != cut["epochs"]
        or checkpoint["best_epoch"] != m_fit.selected(curve, meta["training"])
        or any(e["updates"] != 221 for e in curve)
        or not state
        or any(v["step"].item() != 221 * len(curve) for v in state.values())
    ):
        raise ValueError("Checkpoint, optimizer or epoch does not match")
    ledger = b.read(root / "budget.json")
    if (
        set(ledger) != {key, "setup"}
        or sum(e["train_seconds"] + e["selection_seconds"] for e in curve) > ledger[key]
    ):
        raise ValueError("Prior work not charged")
    print("Validated checkpoint", key, "epochs", len(curve), "updates", len(curve) * 221, flush=True)


def run(node, deadline):
    spec = amended()
    doc = b.read(PLAN)
    current = p.configure()
    current["cd_software"] = cp.inputs()
    if (
        doc["parent"] != SHA
        or doc["seeds"] != list(SEEDS)
        or doc["plan"] != spec["plan"]
        or current != spec["fingerprint"]
        or digest(WORKER) != doc["worker_sha256"]
    ):
        raise ValueError("Changed screen or parent software")
    n = str(node)
    if (
        not math.isfinite(deadline)
        or not 0 < deadline - time.time() <= spec["plan"]["seconds"][n] - doc["prior"][n]
    ):
        raise ValueError("Invalid worker deadline")
    root = BASE / f"train{node}" / "campaign"
    root.mkdir(exist_ok=True, parents=True)
    with FileLock(root / "worker.lock", timeout=0):
        keys = spec["plan"]["shards"][n]
        path = root / "campaign.json"
        info = record(spec, node)
        if path.exists():
            if b.read(path) != info:
                raise ValueError("Changed screen assignment")
        else:
            src = ROOT / f"train{node}" / "campaign"
            resume(src, node, spec, doc["cuts"][n])
            (root / keys[0]).mkdir(exist_ok=True)
            for rel in ("budget.json", keys[0] + "/latest.pt", keys[0] + "/curve.json"):
                shutil.copyfile(src / rel, root / rel)
                if digest(src / rel) != digest(root / rel):
                    raise ValueError("Checkpoint copy failed")
            atomic_json(path, info)
        limits = {k: spec["plan"]["fits"][k] for k in keys}
        clock = runner.Quota(root / "budget.json", deadline, limits)
        try:
            clock.check()
            payload = p.datasets("cuda")
            runner.cd_data.attach(payload[2], payload[1])
            runner.train(root, node, payload, clock, spec, SHA)
        finally:
            clock.flush()
        print("Campaign complete", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", type=int, choices=cp.NODES)
    parser.add_argument("deadline", type=float)
    args = parser.parse_args()
    run(args.node, args.deadline)
