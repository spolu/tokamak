"""Stage B admission only: measure the width-512 stencils; never train or select using this script."""

import gc
import json
from pathlib import Path
from time import perf_counter

import torch

from tokop.cli import campaign as c
from tokop.cli.budget import PER_FIT, TOTAL, Budget, atomic_json
from tokop.data.full import REPORT, load_data
from tokop.data.source import digest

DEST = Path("artifacts/runs/followup/gate/campaign")
PLAN = Path("configs/h100.yaml")
SEEDS = list(range(17, 27))


def io_probe(kind, cfg, batches, budget):
    """Measure serialization + atomic rename of an initialized AdamW state, not just model weights."""
    model, opt = c.initialize(kind, cfg, SEEDS[0], "cuda")
    c.step(model, opt, batches, torch.arange(cfg["batch_size"], device="cuda"), cfg)
    path = DEST / "io.pt"
    try:
        budget.check()
        torch.cuda.synchronize()
        start = perf_counter()
        c.checkpoint(path, {"weights": model.state_dict(), "optimizer": opt.state_dict()})
        torch.cuda.synchronize()
        return {"bytes": path.stat().st_size, "seconds": perf_counter() - start}
    finally:
        path.unlink(missing_ok=True)


def decision(results):
    if any("oom" in r for r in results.values()):
        return "full_batch_oom"
    if any(r["projected_seconds"] > PER_FIT for r in results.values()):
        return "over_2h_per_fit"
    if sum(r["projected_seconds"] for r in results.values()) * len(SEEDS) > TOTAL:
        return "over_12h_matched_stage"
    return "review_before_training"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("H100 required")
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / "gate.json"
    if path.exists():
        raise FileExistsError("Already profiled")
    budget = Budget(DEST / "budget.json")
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = True
    trials = c.settings(PLAN)
    results = {}
    try:
        audit, train, selection, _, _ = load_data()
        cfg = {**trials["training"], "architecture": {"width": 512, "depth": 4}}
        batch = c.tensors(train, audit["stats"], cfg, "cuda")
        val_x = c.inputs(selection, audit["stats"], cfg)
        for kind in ("local", "dilated"):
            gc.collect()
            torch.cuda.empty_cache()
            print("Profiling", kind, flush=True)
            try:
                profile = c.profile(kind, cfg, SEEDS[0], batch, selection, val_x, audit, budget)
                if profile["parameters"] != 25203218:
                    raise ValueError("Unexpected width-512 count")
                profile["projected_seconds"] = (
                    profile["epoch_estimate_s"] * cfg["epochs"] + profile["report_estimate_s"]
                )
                profile["checkpoint"] = io_probe(kind, cfg, batch, budget)
                results[kind] = profile
            except torch.cuda.OutOfMemoryError:
                results[kind] = {"oom": True, "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
            print(kind, results[kind], flush=True)
        record = {
            "status": decision(results),
            "profiles": results,
            "seeds": SEEDS,
            "cfg": cfg,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "runner_sha256": digest(Path(__file__)),
            "profile_code_sha256": digest(Path(c.__file__)),
            "audit_sha256": digest(REPORT / "audit.json"),
        }
        atomic_json(path, record)
        print(json.dumps(record), flush=True)
    finally:
        budget.flush()
    print("Campaign complete", flush=True)


if __name__ == "__main__":
    main()
