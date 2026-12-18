"""Disposable no-recompute H=4 speed scan on one train32 run; never produce fit weights."""

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import GRID, HISTORY, load, origins
from .exports import cohort
from .model import AxialT
from .stats import Transform
from .training import tensors, update

BATCHES = (1, 2, 4, 8)


def choose(scans):
    """Maximize the slower worker's throughput, keeping at least 10% memory headroom."""
    speeds = {}
    for batch in BATCHES:
        rates = []
        for scan in scans:
            (row,) = [r for r in scan["results"] if r["batch"] == batch]
            if not row.get("oom") and row["peak"] <= 0.9 * scan["memory"]:
                rates.append(row["origins_s"])
        if rates and len(rates) == len(scans):
            speeds[batch] = min(rates)
    if not speeds:
        raise ValueError("No common safe batch")
    return max(speeds, key=speeds.get)


def timed(frames, eligible, geo, controls, batch):
    torch.manual_seed(17)
    model = AxialT().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(42)
    positions = torch.arange(1 - HISTORY, 5, device="cuda")

    def step():
        t = torch.as_tensor(rng.choice(eligible, size=batch), device="cuda")
        x = frames[t[:, None] + positions]
        sample = (
            x[:, :HISTORY],
            geo.expand(batch, -1, -1, -1, -1),
            controls.expand(batch, -1),
            x[:, HISTORY:],
        )
        return update(model, opt, sample, bf16=True, recompute=False)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for _ in range(12):
        loss, _ = step()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    return {
        "batch": batch,
        "origins_s": 12 * batch / elapsed,
        "seconds": elapsed,
        "peak": torch.cuda.max_memory_allocated(),
        "loss": loss,
    }


def run(root, transforms):
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name():
        raise ValueError("Expected one H100")
    torch.set_num_threads(4)
    scales = {k: Transform(**{j: np.array(x) for j, x in v.items()}) for k, v in transforms.items()}
    r = load(root, cohort("train32")[0])
    ids = origins(r.frame, 4)
    # Reserve both panels' production footprint; index only the verified training run.
    frames = torch.empty((39782, 9, *GRID), device="cuda")
    for start in range(0, len(r.frame), 32):
        data = scales["fields"].apply(r.fields[start : start + 32], 1)
        frames[start : start + len(data)].copy_(torch.from_numpy(data))
    g, c = tensors(
        (scales["geometry"].apply(r.geometry, 0), scales["controls"].apply(r.controls, 0)), "cuda"
    )
    rows = []
    for batch in BATCHES:
        gc.collect()
        torch.cuda.empty_cache()
        try:
            row = timed(frames, ids, g, c, batch)
        except torch.cuda.OutOfMemoryError:
            row = {"batch": batch, "oom": True}
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    return {
        "memory": torch.cuda.get_device_properties(0).total_memory,
        "results": rows,
        "device": torch.cuda.get_device_name(),
        "recompute": False,
        "horizon": 4,
    }


if __name__ == "__main__":
    with Path("scan.json").open("x") as f:
        json.dump(
            run(Path("inputs"), json.loads(Path("transforms.json").read_bytes())),
            f,
            allow_nan=False,
        )
