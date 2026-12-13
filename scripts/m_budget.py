"""One controller-side lease ledger. Charge M-0 once, reserve wall time before any M-1 launch."""

import math
import os
import time
from pathlib import Path

from filelock import FileLock
from m_batches import read

from tokop.cli.budget import PER_FIT, TOTAL, atomic_json
from tokop.data.source import digest

BASE = Path("artifacts/runs/m")
LEDGER = BASE / "m1-leases.json"
ACQUISITION = BASE / "acquisition-ledger.json"
KEYS = {
    f"{arm}-{contract}-{seed}" for arm in "ABCD" for contract in ("P", "PF") for seed in range(17, 22)
}


def spent(row):
    seconds = row.get("elapsed", row["reserved"])
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid lease duration")
    return seconds


def prior():
    rows = read(ACQUISITION)
    if not rows or any("elapsed" not in row for row in rows):
        raise RuntimeError("Acquisition lease still open")
    return {"sha256": digest(ACQUISITION), "seconds": sum(map(spent, rows))}


def ledger():
    item = prior()
    if not LEDGER.exists():
        if (BASE / "profile/lease.json").exists():
            raise ValueError("Missing prior ledger")
        return {"acquisition": item, "leases": []}
    current = read(LEDGER)
    if current["acquisition"] != item:
        raise ValueError("Changed prior time")
    return current


def charged(book):
    return book["acquisition"]["seconds"] + sum(map(spent, book["leases"]))


def hold(node, phase, seconds, keys=()):
    if node not in range(1, 5) or phase not in ("profile", "fit", "prepare"):
        raise ValueError("Wrong lease type")
    if (
        phase == "prepare"
        and (keys or seconds != 900)
        or phase == "profile"
        and (keys or node != 1)
        or phase == "fit"
        and (not keys or len(set(keys)) != len(keys) or not set(keys) <= KEYS)
    ):
        raise ValueError("Invalid assignments")
    with FileLock(LEDGER.with_suffix(".lock"), timeout=10):
        book = ledger()
        if not math.isfinite(seconds) or seconds < 60 or charged(book) + seconds > TOTAL:
            raise RuntimeError("Aggregate limit")
        for r in book["leases"]:
            if "elapsed" not in r and (
                phase == "profile" or r["phase"] == "profile" or r["node"] == node
            ):
                raise RuntimeError("Unreconciled lease")
            if set(keys) & set(r["keys"]):
                raise RuntimeError("Fit already assigned")
        row = {
            "node": node,
            "phase": phase,
            "keys": list(keys),
            "reserved": seconds,
            "start": time.time(),
            "pid": os.getpid(),
        }
        book["leases"].append(row)
        atomic_json(LEDGER, book)
        return row


def settle(lease):
    # Call only after the provider confirms release; otherwise the reservation stays open.
    with FileLock(LEDGER.with_suffix(".lock"), timeout=10):
        book = ledger()
        (row,) = [
            r
            for r in book["leases"]
            if "elapsed" not in r and all(r[k] == lease[k] for k in ("node", "start", "pid"))
        ]
        row["elapsed"] = time.time() - row["start"]
        spent(row)
        atomic_json(LEDGER, book)
        if charged(book) > TOTAL:
            raise RuntimeError("Provider teardown exceeded aggregate reserve")
        return charged(book)


def activate(leases, plan):
    """Replace temporary staging holds with the full, disjoint assignment in one transaction."""
    with FileLock(LEDGER.with_suffix(".lock"), timeout=10):
        book = ledger()
        live = [r for r in book["leases"] if "elapsed" not in r]
        if (
            not leases
            or len(live) != len(leases)
            or len({l["node"] for l in leases}) != len(leases)
            or any(
                l not in live or l["phase"] != "prepare" or time.time() - l["start"] > 600
                for l in leases
            )
        ):
            raise RuntimeError("Unexpected outstanding reservations")
        previous = {k for r in book["leases"] for k in r["keys"]}
        admitted = plan["review"]["estimates"]
        if (
            set(admitted) != {k for k in KEYS if "-P-" in k}
            or plan["review"]["attempts"][-1]["epochs"] != 30
            or not plan["review"]["attempts"][-1]["admit"]
            or not all(0 < v <= PER_FIT for v in admitted.values())
        ):
            raise ValueError("Not the admitted comparison")
        assigned = set()
        for lease, keys, seconds in zip(leases, plan["shards"], plan["seconds"], strict=True):
            if (
                not keys
                or len(set(keys)) != len(keys)
                or (assigned | previous).intersection(keys)
                or seconds < 900 + sum(math.ceil(admitted[k]) for k in keys)
            ):
                raise ValueError("Duplicate or underfunded fit")
            assigned.update(keys)
            row = live[live.index(lease)]
            row.update(phase="fit", keys=keys, reserved=seconds)
        if assigned != set(admitted) or charged(book) > TOTAL:
            raise RuntimeError("Incomplete or excessive reservation")
        atomic_json(LEDGER, book)
        return charged(book)


def forecasts(profiles, epochs, contracts):
    expected = {f"{a}-{c}" for a in "ABCD" for c in ("P", "PF")}
    if set(profiles) != expected or contracts not in (("P",), ("P", "PF")) or not 1 <= epochs <= 50:
        raise ValueError("Incomplete profiling or unsupported plan")
    estimates = {}
    for seed in range(17, 22):
        for contract in contracts:
            for arm in "ABCD":
                name = f"{arm}-{contract}"
                r = profiles[name]
                seconds = epochs * r["epoch_estimate_s"] + r["report_estimate_s"]
                if r["warmups"] != 5 or r["steps"] != 100 or not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError("Invalid time projection")
                estimates[f"{name}-{seed}"] = seconds
    return estimates


def plan(profiles, used, overhead):
    """No forecast scores enter this choice. Preserve every arm and seed under P first."""
    if not (math.isfinite(used) and 0 < used < TOTAL and 0 < overhead < TOTAL):
        raise ValueError("No valid budget")
    attempts = []
    for contracts, epochs in [(("P", "PF"), 50), *((("P",), n) for n in (50, 40, 30, 20, 15, 10, 5))]:
        estimates = forecasts(profiles, epochs, contracts)
        total = sum(math.ceil(v) for v in estimates.values()) + overhead + used
        accepted = max(estimates.values()) <= PER_FIT and total <= TOTAL
        attempts.append(
            {
                "contracts": list(contracts),
                "epochs": epochs,
                "fits": len(estimates),
                "projected_seconds": total,
                "max_fit_seconds": max(estimates.values()),
                "admit": accepted,
            }
        )
        if accepted:
            return {
                "attempts": attempts,
                "estimates": estimates,
                "used_seconds": used,
                "overhead_seconds": overhead,
            }
    return {"attempts": attempts, "estimates": {}, "used_seconds": used, "overhead_seconds": overhead}
