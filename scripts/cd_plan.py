"""Frozen C2/D2 grid. Admit a single common length from costs, never from scores."""

import math
from pathlib import Path

import cd_data
import cd_model as cd
import cd_smoke
import m_batches as b
import m_profile as p
import yaml

from tokop.cli.budget import PER_FIT, TOTAL
from tokop.data.source import digest

BASE = cd_data.BASE
CONFIG = Path("configs/cd2.yaml")
NODES = tuple(range(1, 5))
SEEDS = tuple(range(17, 22))
SETUP = 1800
GRID = {f"{a}-{s}" for a in cd.ARMS for s in SEEDS}
EXTRA = [
    CONFIG,
    cd_smoke.CERT,
    cd_data.PUBLIC,
    cd_data.META,
    *cd_smoke.FILES,
    *(Path(f"scripts/{k}.py") for k in ("cd_plan", "cd_fit", "cd_run", "scw_cd")),
]
FILES = [*p.FILES, Path("scripts/m_fit.py"), *EXTRA]


def inputs():
    config = yaml.safe_load(CONFIG.read_text())
    if config != {
        "stages": list(cd.ORDER),
        "families": ["C", "D"],
        "seeds": list(SEEDS),
        "contract": "P",
        "inputs": "configs/m1.yaml",
        "reference": "configs/h100.yaml",
        "stage_seconds": TOTAL,
        "fit_seconds": PER_FIT,
        "nodes": 4,
        "setup_seconds_per_node": SETUP,
        "epoch_ceiling": [30, 5],
        "batch": 256,
        "patience": 8,
        "learning_rate": 0.001,
        "gradient_clip": 1.0,
        "profile": {"warmup": 5, "updates": 100, "quantile": 0.95, "epoch_margin": 1.15},
        "bootstrap": {"seed": 17, "draws": 10000},
    }:
        raise ValueError("Protocol changed")
    p.verify_gate()
    cert = b.read(cd_smoke.CERT)
    if (
        cert["software"] != {str(k): digest(k) for k in cd_smoke.FILES}
        or cert["metadata"] != digest(cd_data.PUBLIC)
        or digest(cd_data.META) != b.read(cd_data.PUBLIC)["diagnostics_sha256"]
        or set(cert["checks"]) != set(cd.ARMS)
        or any(
            not v["finite_gradients"]
            or not v["positive_objective_terms"]
            or (k[-1] in "45" and not v["post_update_shell_windows"])
            for k, v in cert["checks"].items()
        )
    ):
        raise ValueError("Missing or stale C2/D2 pilot")
    return {str(k): digest(k) for k in FILES}


def probe_arms(node):
    if node not in NODES:
        raise ValueError("Unknown M node")
    return cd.ARMS[node - 1 :: 4]


def partition():
    # 10 fits/stage, alternating 3/2 per worker. Rotate arms and seeds across all four.
    shards = {str(n): [] for n in NODES}
    for i, stage in enumerate(cd.ORDER):
        for j, seed in enumerate(SEEDS):
            for a, family in enumerate("CD"):
                slot = (2 * j + a + 2 * i + j // 2) % 4
                shards[str(slot + 1)].append(f"{family}2.{stage}-{seed}")
    return shards


def check_profiles(profiles):
    if set(profiles) != set(cd.ARMS):
        raise ValueError("Incomplete profiling")
    checks = b.read(cd_smoke.CERT)["checks"]
    for name, row in profiles.items():
        io = row["checkpoint"]
        if (
            row["warmups"] != 5
            or row["steps"] != 100
            or row["microbatch"] not in (256, 128, 64, 32, 16)
            or not io["reloaded"]
            or row["parameters"] != checks[name]["parameters"]
            or not 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"]
            or row["node"] not in NODES
            or name not in probe_arms(row["node"])
            or (name[-1] in "45" and not row["shell_windows"])
        ):
            raise ValueError("Invalid probe")
        estimate = p.estimates(row["updates_s"], row["validation_s"], io, row["panel_s"], 56410)
        if any(not math.isclose(row[k], v, rel_tol=1e-10) for k, v in estimate.items()):
            raise ValueError("Projection mismatch")


def admit(profiles, prior=0):
    check_profiles(profiles)
    if not math.isfinite(prior) or prior < 0:
        raise ValueError("Invalid prior allocation")
    shards = partition()
    overhead = math.ceil((prior + len(NODES) * SETUP) / len(cd.ORDER))
    attempts = []
    for epochs in range(30, 4, -1):
        estimates = {
            name: math.ceil(epochs * row["epoch_estimate_s"] + row["report_estimate_s"])
            for name, row in profiles.items()
        }
        totals = {
            str(k): overhead + len(SEEDS) * sum(estimates[f"{a}2.{k}"] for a in "CD") for k in cd.ORDER
        }
        attempts.append(
            {"epochs": epochs, "max_stage": max(totals.values()), "max_fit": max(estimates.values())}
        )
        if max(totals.values()) <= TOTAL and max(estimates.values()) <= PER_FIT:
            fits = {k: estimates[k.split("-")[0]] for k in sorted(GRID)}
            return {
                "epochs": epochs,
                "attempts": attempts,
                "shards": shards,
                "prior": prior,
                "stage_seconds": totals,
                "per_stage_overhead": overhead,
                "fits": fits,
                "seconds": {n: SETUP + sum(fits[k] for k in keys) for n, keys in shards.items()},
            }
    raise RuntimeError("No complete five-seed C2/D2 comparison fits")


def metadata(spec, key, fingerprint):
    if key not in GRID:
        raise ValueError("Unknown fit")
    name, seed = key.split("-")
    return {
        "name": name,
        "seed": int(seed),
        "fingerprint": fingerprint,
        "training": {
            "epochs": spec["plan"]["epochs"],
            "patience": 8,
            "batch": p.BATCH,
            "microbatch": spec["profiles"][name]["microbatch"],
        },
    }
