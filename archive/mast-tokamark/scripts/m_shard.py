"""Run exactly one centrally assigned list of pre-admitted M-1 fits."""

import argparse
import math
import os
import time
from pathlib import Path

import m_budget
import m_fit as fit
import m_profile as p
from filelock import FileLock

from tokop.cli.budget import Budget, atomic_json
from tokop.data.source import digest

FILES = [Path("scripts") / (name + ".py") for name in ("m_budget", "m_fit", "m_shard")]


def software():
    return {str(k): digest(k) for k in FILES}


def partition(estimates, nodes):
    if not 1 <= nodes <= 4 or not estimates or not estimates.keys() <= m_budget.KEYS:
        raise ValueError("Invalid sharding inputs")
    contracts = sorted({key.split("-")[1] for key in estimates})
    if contracts not in (["P"], ["P", "PF"]):
        raise ValueError("Primary P comparison required")
    shards = [[] for _ in range(nodes)]
    for seed in range(17, 22):
        for j, c in enumerate(contracts):
            for i, arm in enumerate("ABCD"):
                shard = (i + seed - 17 + j) % nodes
                shards[shard].append(f"{arm}-{c}-{seed}")
    if {key for jobs in shards for key in jobs} != estimates.keys():
        raise ValueError("Incomplete comparison")
    return shards


def assignment(profiles, used, nodes, allowance=600):
    if not 1 <= nodes <= 4 or allowance < 600:
        raise ValueError("Insufficient deployment allowance")
    review = m_budget.plan(profiles, used, nodes * allowance)
    if not review["estimates"]:
        raise RuntimeError("No complete P comparison fits")
    shards = partition(review["estimates"], nodes)
    seconds = [allowance + sum(math.ceil(review["estimates"][key]) for key in jobs) for jobs in shards]
    return {"review": review, "shards": shards, "seconds": seconds, "code": software()}


def metadata(plan, profiles, key, fingerprint):
    name, seed = key.rsplit("-", 1)
    if key not in plan["review"]["estimates"]:
        raise ValueError("Unassigned fit")
    return {
        "name": name,
        "seed": int(seed),
        "fingerprint": fingerprint,
        "training": {
            "epochs": plan["review"]["attempts"][-1]["epochs"],
            "patience": 8,
            "microbatch": profiles[name]["microbatch"],
            "batch": p.BATCH,
        },
    }


class Lease(Budget):
    def __init__(self, path, deadline):
        super().__init__(path)
        self.deadline = deadline

    def check(self):
        super().check()
        if self.deadline - time.time() <= 10:
            raise RuntimeError("End of reserved shard time")


def run(index, deadline):
    base = p.BASE / "training"
    root = base / f"node{index}" / "campaign"
    root.mkdir(exist_ok=True, parents=True)
    spec = p.b.read(base / "plan.json")
    plan = spec["assignment"]
    profiles = p.b.read(p.ROOT / "profile.json")
    previous = p.b.read(p.ROOT / "campaign.json")
    review = plan["review"]
    count = len(plan["shards"])
    if (
        index not in range(1, count + 1)
        or not math.isfinite(deadline)
        or not 0 < deadline - time.time() <= plan["seconds"][index - 1]
        or spec["profile_sha256"] != digest(p.ROOT / "profile.json")
        or spec["configuration_sha256"] != digest(p.ROOT / "campaign.json")
        or assignment(profiles, review["used_seconds"], count, review["overhead_seconds"] // count)
        != plan
    ):
        raise ValueError("Invalid reservation or altered training plan")
    keys = plan["shards"][index - 1]
    fingerprint = digest(base / "plan.json")
    with FileLock(root / "campaign.lock", timeout=0):
        budget = Lease(root / "budget.json", deadline)
        try:
            budget.check()
            current = p.configure()
            if current != previous:
                raise ValueError("Runtime differs from profiling host")
            record = {"node": index, "keys": keys, "fingerprint": fingerprint}
            if (root / "campaign.json").exists() and p.b.read(root / "campaign.json") != record:
                raise ValueError("Changed shard")
            atomic_json(root / "campaign.json", record)
            audit, windows, data, obj = p.datasets("cuda")
            remaining = {key: review["estimates"][key] for key in keys}
            for key in keys:
                path = root / key
                meta = metadata(plan, profiles, key, fingerprint)
                if (path / "scores.json").exists():
                    fit.verified(path, meta)
                    remaining[key] = 0
            print("Validated shard", index, keys, flush=True)
            for key in keys:
                if not remaining[key]:
                    continue
                path = root / key
                meta = metadata(plan, profiles, key, fingerprint)
                budget.approve(remaining)
                if time.time() + sum(remaining.values()) > deadline:
                    raise RuntimeError("Not enough reserved time for outstanding fits")
                budget.select(key)
                fit.training(path, meta, audit, windows, data, obj, budget, "cuda")
                fit.evaluate(path, meta, audit, windows, data, budget, "cuda")
                fit.verified(path, meta)
                budget.select("setup")
                remaining[key] = 0
                print("Verified", key, flush=True)
        finally:
            budget.flush()
        print("Campaign complete", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(1, 5))
    parser.add_argument("deadline", type=float)
    args = parser.parse_args()
    run(args.index, args.deadline)
