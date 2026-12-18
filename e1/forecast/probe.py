"""Single-GPU engineering probe. Pilot-only, bounded updates, no retained model."""

import argparse
import gc
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .data import load
from .exports import cohort
from .model import AxialT, rollout_loss
from .stats import Windows, fit
from .training import contract, resume, save, tensors, update

SEED = 17
LR = 3e-4
# horizon, batch sizes, warmup updates, timed updates
SCHEDULE = ((1, (1, 4, 8, 16), 3, 12), (4, (1, 4), 2, 6), (16, (1, 2), 1, 3), (64, (1,), 1, 2))


def emit(event, **values):
    print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)


def precision(model, batch):
    """Same initial weights, history and target. Autocast only; no optimizer step."""

    def measure(bf16):
        model.zero_grad(set_to_none=True)
        with torch.autocast(batch[0].device.type, dtype=torch.bfloat16, enabled=bf16):
            loss = rollout_loss(model, *batch)
        loss.backward()
        gradient = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
        if not torch.isfinite(loss) or not gradient.isfinite().all() or not gradient.norm() > 0:
            raise FloatingPointError("Invalid probe loss or gradient")
        return loss.item(), gradient

    fp32, g = measure(False)
    bf16, h = measure(True)
    model.zero_grad(set_to_none=True)
    return {
        "fp32": fp32,
        "bf16": bf16,
        "relative_loss_delta": abs(fp32 - bf16) / fp32,
        "relative_gradient_delta": ((g - h).norm() / g.norm()).item(),
        "gradient_cosine": torch.nn.functional.cosine_similarity(g, h, dim=0).item(),
    }


def fixed_batch(model, optimizer, batch, guard, steps=32, *, scheduler=None):
    """A plumbing check on a single batch, not a held-out score."""
    losses = []
    for _ in range(steps):
        guard()
        loss, _ = update(model, optimizer, batch, bf16=True)
        if scheduler is not None:
            scheduler.step()
        losses.append(loss)
    with torch.no_grad(), torch.autocast(batch[0].device.type, dtype=torch.bfloat16):
        final = rollout_loss(model, *batch).item()
    if not math.isfinite(final):
        raise FloatingPointError("Nonfinite final loss")
    return {"updates": steps, "before": losses[0], "after": final, "minimum": min(*losses, final)}


def checkpoint_probe(model, scales, fixed, rng, guard):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1, total_iters=32)
    result = fixed_batch(model, optimizer, fixed, guard, scheduler=scheduler)
    emit("fixed_batch", **result)
    if result["after"] >= result["before"]:
        raise RuntimeError("Fixed example failed to improve")
    here = Path(__file__).parent
    code = hashlib.sha256()
    for path in sorted(here.glob("*.py")) + [here.parent / "uv.lock"]:
        code.update(path.name.encode())
        code.update(path.read_bytes())
    identity = contract(
        model,
        scales,
        revision=code.hexdigest(),
        settings={"seed": SEED, "batch": 1, "horizon": 1, "lr": LR, "bf16": True},
    )
    state = {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "rng": rng,
        "identity": identity,
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixed.pt"
        guard()
        torch.cuda.synchronize()
        start = time.perf_counter()
        h = save(path, step=result["updates"], **state)
        elapsed = time.perf_counter() - start
        # Perturb one tensor so that a no-op restore cannot pass.
        p = next(model.parameters())
        expected = p.detach().clone()
        with torch.no_grad():
            p.zero_()
        start = time.perf_counter()
        step = resume(path, h, **state)
        torch.cuda.synchronize()
        restored = time.perf_counter() - start
        if not torch.equal(p, expected) or step != result["updates"]:
            raise ValueError("Restore mismatch")
        emit("checkpoint", bytes=path.stat().st_size, save_s=elapsed, restore_s=restored)


def timed(windows, size, warmup, steps, guard):
    """Synchronized wall time includes sampling, host-to-device copy and the AdamW update."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = AxialT().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    recompute = windows.horizon > 1

    def step():
        guard()
        batch = tensors(windows.sample(rng, size), "cuda")
        return update(model, opt, batch, bf16=True, recompute=recompute)

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(steps):
        start = time.perf_counter()
        loss, norm = step()
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
    return {
        "warmup": warmup,
        "updates": steps,
        "recompute": recompute,
        "seconds": sum(durations),
        "median_s": float(np.median(durations)),
        "origins_s": steps * size / sum(durations),
        "predicted_frames_s": windows.horizon * steps * size / sum(durations),
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "last_loss": loss,
        "last_gradient_norm": norm,
    }


def matches_gpu(device, name):
    if device == "h100":
        return "H100" in name
    model = {"rtx4500b": "4500", "rtx6000b": "6000"}.get(device)
    return model is not None and all(part in name for part in ("RTX", model, "Blackwell"))


def probe(root, device="h100"):
    started = time.monotonic()

    def guard():
        if (
            time.monotonic() - started > 1200
            or (root / "HOLD").exists()
            or (root / "HOLD").is_symlink()
        ):
            raise RuntimeError("Probe timeout or HOLD")

    guard()
    if (
        torch.cuda.device_count() != 1
        or not matches_gpu(device, torch.cuda.get_device_name(0))
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(f"Requires one visible BF16-capable {device}")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    emit(
        "device",
        gpu=torch.cuda.get_device_name(0),
        torch_cuda=torch.version.cuda,
        torch=str(torch.__version__),
        seed=SEED,
    )
    runs = [load(root, c) for c in cohort("pilot")]
    loaded = time.monotonic()
    scales = fit(runs, "pilot")
    emit("inputs", runs=len(runs), load_s=loaded - started, fit_s=time.monotonic() - loaded)
    guard()
    measured = []
    for horizon, sizes, warmup, steps in SCHEDULE:
        guard()
        windows = Windows(runs, "pilot", scales, horizon)
        if horizon == 1:
            model = AxialT().cuda()
            rng = np.random.default_rng(SEED)
            fixed = tensors(windows.sample(rng, 1), "cuda")
            cmp = precision(model, fixed)
            emit("precision", **cmp)
            if cmp["relative_loss_delta"] > 0.02 or cmp["gradient_cosine"] < 0.98:
                raise RuntimeError("Inspect BF16 discrepancy")
            checkpoint_probe(model, scales, fixed, rng, guard)
            del fixed, model
        for size in sizes:
            guard()
            gc.collect()
            torch.cuda.empty_cache()
            try:
                result = timed(windows, size, warmup, steps, guard)
            except torch.cuda.OutOfMemoryError:
                emit("out_of_memory", horizon=horizon, batch=size)
                break
            emit("timed", horizon=horizon, batch=size, **result)
            measured.append(horizon)
        del windows
    if set(measured) != {h for h, *_ in SCHEDULE}:
        raise RuntimeError("At least one horizon has no successful measurement")
    emit("complete", wall_s=time.monotonic() - started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", required=True, choices=["h100", "rtx6000b", "rtx4500b"])
    args = parser.parse_args()
    probe(args.root, args.device)
