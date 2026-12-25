"""E1 · direct H=1, H=4 and H=8 controls at 200k predicted training frames each."""

import gc
import time

import numpy as np
import torch

from .fit import Schedule, train
from .model import AxialT
from .panels import prepare
from .startup import optimizer_step


def schedule(horizon):
    if horizon == 1:
        # Keep the original H=1 batch, seeds and 2% warmup fraction.
        return Schedule(
            updates=50_000,
            warmup=1_000,
            log_every=200,
            recover_every=1_000,
            select_at=(10_000, 25_000, 50_000),
        )
    if horizon not in (4, 8):
        raise ValueError("Expected H=1, H=4 or H=8")
    return Schedule(
        horizon=horizon,
        batch=32 // horizon,
        updates=6250,
        warmup=250,
        log_every=25,
        recover_every=125,
        select_at=(1250, 3125, 6250),
        sample_seed=117,
        eight_every=625,
    )


def capacity_check(training, plan, guard, *, factory=AxialT):
    """Check two real updates including AdamW allocation. No state survives this probe."""
    torch.manual_seed(173)
    model = factory(history=training.history).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=plan.peak_lr, weight_decay=plan.decay)
    rng = np.random.default_rng(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    update = optimizer_step(training)
    losses = []
    for _ in range(2):
        guard()
        sample = training.sample(rng, plan.batch, horizon=plan.horizon)
        loss, _ = update(model, opt, sample, bf16=True, recompute=False)
        losses.append(loss)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    memory = torch.cuda.get_device_properties(0).total_memory
    if peak > 0.90 * memory:
        raise RuntimeError("Insufficient GPU memory headroom")
    return {"losses": losses, "seconds": time.monotonic() - start, "peak": peak, "memory": memory}


def launch(root, dest, revision, publish, guard, *, horizon):
    plan = schedule(horizon)
    if (
        torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Isolate one BF16 H100 per process")
    guard()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    print("scratch", plan, "device", torch.cuda.get_device_name(), torch.__version__, flush=True)
    training, valid, baselines = prepare(root, "cuda")
    for steps, expected in [(4, (26774, 12480)), (8, (26646, 12416))]:
        counts = tuple(sum(map(len, p.support(steps))) for p in (training, valid))
        if counts != expected:
            raise ValueError(f"Unexpected H={steps} support")
    guard()
    check = capacity_check(training, plan, guard)
    print("verified panels and no-recompute training footprint", check, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(plan.seed)
    return train(
        AxialT().cuda(),
        training,
        valid,
        baselines | {"capacity": check},
        dest,
        revision,
        publish,
        guard,
        plan=plan,
        track_four=horizon == 1,
    )
