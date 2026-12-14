"""Independent matched follow-ups. Never write into the original campaign directory."""

import json
from hashlib import sha256
from pathlib import Path

import torch
import yaml
from filelock import FileLock

from tokop.cli import campaign as c
from tokop.cli.budget import Budget, atomic_json
from tokop.data.full import REPORT, load_data
from tokop.data.source import digest
from tokop.run import inputs

OUT = Path("artifacts/runs/followup/campaign")
PLAN = Path("configs/followup.yaml")


def settings():
    plan = yaml.safe_load(PLAN.read_text())
    reference = c.settings(Path(plan["reference"]))
    arms = {}
    for name, spec in plan["arms"].items():
        arch = spec.copy()
        kind, protocol = arch.pop("kind"), arch.pop("protocol")
        if protocol not in ("benchmark_replay", "command_only") or not name.isidentifier():
            raise ValueError(name)
        arms[name] = (kind, {**reference["training"], "protocol": protocol, "architecture": arch})
    keys = [key for stage in plan["stages"].values() for key in stage]
    if sorted(keys) != sorted(arms) or len(set(plan["seeds"])) != len(plan["seeds"]):
        raise ValueError("Invalid arm or seed keys")
    return plan, arms


def guard(plan, arms):
    h = sha256()
    for path in [*sorted(Path("src/tokop").rglob("*.py")), Path(__file__), Path("uv.lock")]:
        h.update(path.read_bytes())
    spec = {
        "plan": plan,
        "arms": json.loads(json.dumps(arms)),
        "audit": digest(REPORT / "audit.json"),
        "software": h.hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "precision": "float32",
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
    path = OUT / "campaign.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Changed follow-up inputs or code")
    atomic_json(path, spec)


def check_past(w, stats, trial, model, device):
    """Change the value AND missingness of every sample at or beyond the cut."""
    import numpy as np

    altered = w.take(slice(None))
    future = ~(w.actuator_t < w.t0[:, None, None])
    altered.actuator_x = np.where(
        future, np.where(np.isfinite(w.actuator_x), np.nan, 1e10), w.actuator_x
    )
    original = inputs(w, stats, trial)
    modified = inputs(altered, stats, trial)
    for a, b in zip(original, modified, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    if original[2].numpy()[np.concatenate((future, future), -1)].any():
        raise AssertionError("Future actuator feature or mask retained")
    with torch.no_grad():
        model.eval()
        out = [model(*(a.to(device) for a in group)) for group in (original, modified)]
        torch.testing.assert_close(*out, rtol=0, atol=0)
    return int(future.sum())


def stage(name, keys, plan, arms, data, budget):
    audit, train, selection, evaluation, cases = data
    stats = audit["stats"]
    common = arms[keys[0]][1]
    if any(arms[k][1]["protocol"] != common["protocol"] for k in keys):
        raise ValueError("Do not share tensors between different protocols")
    batches = c.tensors(train, stats, common, "cuda")
    val_x = inputs(selection, stats, common)
    timings = {}
    estimates = {}
    for label in keys:
        kind, trial = arms[label]
        print("Profiling", label, flush=True)
        measured = c.profile(kind, trial, plan["seeds"][0], batches, selection, val_x, audit, budget)
        if trial["protocol"] == "command_only":
            model, _ = c.initialize(kind, trial, plan["seeds"][0], "cuda")
            measured["masked_entries_checked"] = check_past(
                selection.take(slice(0, 256)), stats, trial, model, "cuda"
            )
            del model
        timings[label] = measured
        print("Measured", label, measured, flush=True)
        for seed in plan["seeds"]:
            key = f"{label}-{seed}"
            estimates[key] = c.remaining(OUT / key, measured, trial)
    print(f"{name} projected: {sum(estimates.values()) / 3600:.3f} hours", flush=True)
    atomic_json(OUT / f"profile-{name}.json", {"profiles": timings, "projected_seconds": estimates})
    budget.approve(estimates)
    for seed in plan["seeds"]:
        for label in keys:
            key = f"{label}-{seed}"
            path = OUT / key
            kind, trial = arms[label]
            if (path / "scores.json").exists():
                row = json.loads((path / "scores.json").read_text())
                if (
                    digest(path / "pred.npy") != row["prediction_sha256"]
                    or digest(path / "best.pt") != row["checkpoint_sha256"]
                ):
                    raise ValueError(f"{key}: changed results")
            else:
                budget.approve(estimates)
                budget.select(key)
                c.train_fit(path, kind, trial, seed, batches, selection, val_x, audit, "cuda", budget)
                row = c.evaluate_fit(path, evaluation, cases, audit, "cuda", budget)
                budget.select("setup")
            estimates[key] = 0
            print(key, "report NRMSE", row["report"]["nrmse"], flush=True)
    print("Stage finished", name, flush=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("H100 required")
    plan, arms = settings()
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUT / "campaign.lock", timeout=0):
        guard(plan, arms)
        data = None
        for name, keys in plan["stages"].items():
            budget = Budget(OUT / f"budget-{name}.json")
            try:
                budget.check()
                if data is None:
                    data = load_data()
                    print(
                        "Validated train/selection/report, upstream persistence and frozen events",
                        flush=True,
                    )
                stage(name, keys, plan, arms, data, budget)
            finally:
                budget.flush()
            torch.cuda.empty_cache()
        print("Campaign complete", flush=True)


if __name__ == "__main__":
    main()
