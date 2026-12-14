"""M-1 timing only. Discard disposable weights; no fit or score-based admission here."""

import gc
import math
import os
from pathlib import Path
from time import perf_counter

import m_batches as b
import m_smoke as smoke
import m_verify
import numpy as np
import torch
import yaml
from filelock import FileLock
from m_model import Maximal
from m_objective import evictions

from tokop.cli.budget import Budget, atomic_json
from tokop.cli.campaign import STEPS, WARMUP
from tokop.data.full import load_data
from tokop.data.source import digest
from tokop.data.windows import PROFILES, normalization
from tokop.metrics.scores import score

BASE = Path("artifacts/runs/m")
ROOT = BASE / "profile/campaign"
CERT = BASE / "acquisition/campaign"
PUBLIC = Path("artifacts/m")
ARMS = tuple(f"{arm}-{contract}" for contract in ("P", "PF") for arm in "ABCD")
BATCH = 256
SCRIPTS = (
    "m_model",
    "m_batches",
    "m_objective",
    "m_smoke",
    "m_payload",
    "m_data",
    "m_zero",
    "m_verify",
    "m_profile",
    "energy_geometry",
    "energy_data",
)
FILES = [
    *sorted(Path("src/tokop").rglob("*.py")),
    *(Path("scripts") / (name + ".py") for name in SCRIPTS),
    Path("uv.lock"),
    Path("configs/h100.yaml"),
    Path("configs/m1.yaml"),
    Path("configs/pulses.yaml"),
    Path("artifacts/full/audit.json"),
    Path("artifacts/next/07-history.json"),
    *(
        PUBLIC / name
        for name in ("M-1-smoke.json", "M-0-training.json", "M-0-support.json", "M-0-audit.json")
    ),
]
SUMMARIES = {
    b.PAYLOAD / stage / "summary.json": CERT / (stage + "-payload.json")
    for stage in ("train", "validation")
}


def verify_gate():
    gate = b.read(PUBLIC / "M-0-training.json")
    pilot = b.read(PUBLIC / "M-0-audit.json")
    support = b.read(PUBLIC / "M-0-support.json")
    if (
        not gate["passed"]
        or not pilot["passed"]
        or gate["checks"] != pilot["checks"]
        or gate["shots"] != 5541
        or support["gate_sha256"] != digest(PUBLIC / "M-0-training.json")
        or b.read(CERT / "training.json") != gate
        or b.read(CERT / "support.json") != support
        or support["verifier_sha256"] != digest(Path("scripts/m_verify.py"))
        or b.read(CERT / "validation-sources.json")["shots"] != 1357
    ):
        raise ValueError("Missing or changed M-0 evidence")
    for path, cert in SUMMARIES.items():
        info = b.read(path)
        if info != b.read(cert) or info["code_sha256"] != digest(Path("scripts/m_payload.py")):
            raise ValueError("Unverified magnetic payload")
    if any(
        digest(Path("scripts") / (name + ".py")) != sha
        for name, sha in b.read(PUBLIC / "M-1-smoke.json")["code"].items()
    ):
        raise ValueError("Changed M-1 implementation since pilot")


def software():
    return {str(p): digest(p) for p in FILES}


def configure():
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
    ):
        raise RuntimeError("Expected one dedicated H100")
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("Unexpected precision")
    verify_gate()
    cfg = yaml.safe_load(Path("configs/m1.yaml").read_text())["experiment"]
    recipe = yaml.safe_load(Path("configs/h100.yaml").read_text())["training"]
    if (
        cfg["seeds"] != list(range(17, 22))
        or cfg["architectures"] != list("ABCD")
        or cfg["contracts"] != ["P", "PF"]
        or cfg["total_seconds"] != 43200
        or cfg["per_fit_seconds"] != 7200
        or [recipe[k] for k in ("batch_size", "epochs", "patience", "learning_rate", "clip_norm")]
        != [256, 50, 8, 0.001, 1.0]
        or (WARMUP, STEPS) != (5, 100)
    ):
        raise ValueError("Changed M-1 protocol")
    return {
        "software": software(),
        "payload": {p.parent.name: digest(p) for p in SUMMARIES},
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "precision": "float32",
        "tf32": False,
        "cudnn_benchmark": True,
        "effective_batch": BATCH,
    }


def datasets(device, *, recount=False):
    audit, train, selection, report, cases = load_data()
    windows = {
        "train": train,
        "selection": selection,
        "report": report,
        **{k: v[0] for k, v in cases.items()},
    }
    if {k: len(w.shot_id) for k, w in windows.items()} != {
        "train": 56410,
        "selection": 1000,
        "report": 12570,
        "isolated": 2,
        "sustained": 72,
    }:
        raise ValueError("Wrong window layout")
    stats = b.training_stats()
    obj = b.objective(stats, device)
    data = {}
    for k, w in windows.items():
        print("Checking", k, len(w.shot_id), flush=True)
        data[k] = b.load(w, k, audit["stats"], stats, device)
    if recount:
        result = {k: m_verify.payload_support(w, k) for k, w in windows.items()}
        result["sensors_used"] = int(stats["sensor_use"].sum())
        result["validation_sources"] = b.read(CERT / "validation-sources.json")
        atomic_json(ROOT / "payload-audit.json", result)
    return audit, windows, data, obj


def initialize(name, seed, device):
    if name not in ARMS or seed not in range(17, 22):
        raise ValueError("Unplanned fit")
    torch.manual_seed(seed)
    model = Maximal(*name.split("-")).to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=0.001)


def epoch_inputs(n, seed, epoch, device):
    if not 1 <= epoch <= 50:
        raise ValueError("Reserved or invalid training epoch")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + epoch)).to(device)
    return order, evictions(n, seed, epoch, device)


@torch.no_grad()
def predict(model, inputs, stats, size, budget):
    model.eval()
    out = []
    for start in range(0, len(inputs.profiles), size):
        budget.check()
        out.append(model(*inputs.take(slice(start, start + size))).forecast.cpu())
    mean, std = normalization(stats, PROFILES)
    pred = torch.cat(out).numpy() * std + mean
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite forecast")
    return pred


def selection_score(model, windows, data, audit, size, budget):
    pred = predict(model, data["selection"].inputs, audit["stats"], size, budget)
    return score(windows["selection"], pred, audit["stats"], evaluator_std=audit["evaluator_std"])[
        "nrmse"
    ]


def durable(path, state):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)


def checkpoint_io(path, model, opt, name, inputs):
    started = perf_counter()
    durable(path, {"weights": model.state_dict(), "optimizer": opt.state_dict()})
    saved = perf_counter()
    row = torch.load(path, map_location="cpu", weights_only=True)
    read = perf_counter() - saved
    if not row["optimizer"]["state"]:
        raise ValueError("Profiling uninitialized optimizer")
    copy, copy_opt = initialize(name, 17, inputs.profiles.device)
    copy.load_state_dict(row["weights"])
    copy_opt.load_state_dict(row["optimizer"])
    if len(copy_opt.state) != len(opt.state):
        raise ValueError("Incomplete optimizer")
    with torch.no_grad():
        for actual, expected in zip(copy.eval()(*inputs), model.eval()(*inputs), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    size = path.stat().st_size
    path.unlink()
    return {"write_s": saved - started, "read_s": read, "bytes": size, "reloaded": True}


def estimates(timings, validation_s, io, panel_s, n):
    if (
        len(timings) != 100
        or min(timings) <= 0
        or not np.isfinite(timings).all()
        or not all(
            math.isfinite(x) and x >= 0 for x in (validation_s, io["write_s"], io["read_s"], panel_s)
        )
    ):
        raise ValueError("Invalid probe")
    p95 = float(np.quantile(timings, 0.95))
    epoch = (math.ceil(n / BATCH) * p95 + panel_s + validation_s + max(1.0, 2 * io["write_s"])) * 1.15
    # Clean reporting and a separate fixed corruption pass; provision for scoring and transfer.
    report = 60 + io["read_s"] + validation_s * 2 * (12570 + 74) / 1000
    return {
        "p95_s": p95,
        "median_s": float(np.median(timings)),
        "epoch_estimate_s": epoch,
        "report_estimate_s": report,
    }


def measure(name, micro, audit, windows, data, obj, budget):
    torch.cuda.reset_peak_memory_stats()
    model, opt = initialize(name, 17, "cuda")
    n = len(data["train"])
    torch.cuda.synchronize()
    start = perf_counter()
    order, panel = epoch_inputs(n, 17, 1, "cuda")
    torch.cuda.synchronize()
    panel_s = perf_counter() - start
    timings = []
    for i in range(WARMUP + STEPS):
        budget.check()
        batch = order[BATCH * i : BATCH * (i + 1)]
        if len(batch) != BATCH:
            raise ValueError("Partial timing batch")
        torch.cuda.synchronize()
        start = perf_counter()
        terms, norm = smoke.step(model, opt, data["train"], batch, panel, obj, micro=micro, limit=budget)
        torch.cuda.synchronize()
        dt = perf_counter() - start
        if not torch.isfinite(terms).all() or not torch.isfinite(norm):
            raise ValueError("Nonfinite probe")
        if i >= WARMUP:
            timings.append(dt)
        if len(timings) in (25, 50, 75, 100):
            print(
                name,
                len(timings),
                "updates",
                round(1000 * float(np.median(timings)), 2),
                "ms median",
                flush=True,
            )
    start = perf_counter()
    err = selection_score(model, windows, data, audit, micro, budget)
    torch.cuda.synchronize()
    val = perf_counter() - start
    if not math.isfinite(err):
        raise ValueError("Nonfinite selection")
    check = data["selection"].inputs.take(slice(0, min(32, micro)))
    smoke.invariants(model, check)
    io = checkpoint_io(ROOT / "probe.pt", model, opt, name, check)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != b.read(PUBLIC / "M-1-smoke.json")["checks"][name]["parameters"]:
        raise ValueError("Architecture changed")
    return {
        "parameters": parameters,
        "microbatch": micro,
        "warmups": WARMUP,
        "steps": len(timings),
        "panel_s": panel_s,
        "validation_s": val,
        "checkpoint": io,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "checked_windows": len(check.profiles),
        "updates_s": timings,
        **estimates(timings, val, io, panel_s, n),
    }


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    with FileLock(ROOT / "campaign.lock", timeout=0):
        budget = Budget(ROOT / "budget.json")
        try:
            budget.check()
            spec = configure()
            path = ROOT / "campaign.json"
            if path.exists() and b.read(path) != spec:
                raise ValueError("Changed profile fingerprint")
            atomic_json(path, spec)
            audit, windows, data, obj = datasets("cuda", recount=True)
            out = ROOT / "profile.json"
            profiles = b.read(out) if out.exists() else {}
            for name in ARMS:
                if name in profiles:
                    continue
                failures = []
                for micro in (256, 128, 64, 32, 16):
                    budget.check()
                    gc.collect()
                    torch.cuda.empty_cache()
                    print("Profiling", name, "microbatch", micro, flush=True)
                    try:
                        row = measure(name, micro, audit, windows, data, obj, budget)
                    except torch.cuda.OutOfMemoryError:
                        failures.append(micro)
                        print("OOM", name, micro, flush=True)
                        continue
                    row["oom_microbatches"] = failures
                    profiles[name] = row
                    atomic_json(out, profiles)
                    print(name, "projected epoch seconds", round(row["epoch_estimate_s"], 2), flush=True)
                    break
                else:
                    raise RuntimeError("No feasible microbatch")
            if set(profiles) != set(ARMS):
                raise ValueError("Missing comparisons")
        finally:
            budget.flush()
        print("Campaign complete", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    run()
