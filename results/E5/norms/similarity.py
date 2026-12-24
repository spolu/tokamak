"""Read-only comparison of audited training logs. Fixed prefix through 640k targets."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from ..grid.curves import load

RUNS = ("xxl-1.6m", "rmse", "mae", "relative", "xxl-1m")
METRICS = ("train_loss", "valid_loss", "valid_h4_loss", "valid_lead_4")
END = 160000
BLOCK = 10000


def tails(norms):
    """Normalize within each run and block. Count shared high-norm update indices, not values."""
    if norms.shape != (len(RUNS), END) or not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid gradient log")
    x = norms[:, BLOCK:].reshape(len(RUNS), -1, BLOCK)
    q = np.quantile(x, [0.5, 0.99, 0.999], axis=2)
    high = (x >= q[1, :, :, None]).reshape(len(RUNS), -1).astype(int)
    if not (high.sum(1) == 1500).all():
        raise ValueError("Ambiguous top percentile")
    return np.median(q[1:] / q[0], axis=2), high @ high.T / 1500


def audit(folders):
    common, draws, logs, monitors, checkpoints = [], [], [], [], []
    for i, (name, folder) in enumerate(zip(RUNS, folders, strict=True)):
        item = load(folder / "identity.json")
        item.pop("revision")
        cfg = item["settings"]
        if (
            cfg.pop("run") != name
            or cfg.pop("world") != (4 if i == 0 else 2)
            or cfg.pop("devices") != ([4, 5, 6, 7] if i == 0 else [0, 1])
            or cfg["batch"] != 4
            or cfg["seed"] != 17
            or cfg["updates"] != (250000 if name == "xxl-1m" else 400000)
        ):
            raise ValueError("Wrong run, batch or layout")
        manifest = folder.parents[2] / "draws.json"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != cfg["proofs"].pop("draws.json"):
            raise ValueError("Changed sampler manifest")
        if name == "xxl-1m":
            for k in ("updates", "warmup", "select_at"):
                cfg.pop(k)
        common.append(item)
        stream = load(manifest)
        draws.append([stream[str(k)] for k in range(BLOCK, END + 1, BLOCK)])
        records = [load(folder / f"monitor/{k:06}.json")["curve"] for k in range(BLOCK, END + 1, BLOCK)]
        if [r["examples"] for r in records] != list(range(BLOCK * 4, END * 4 + 1, BLOCK * 4)):
            raise ValueError("Wrong monitor support")
        checkpoints.extend(r["checkpoint_sha256"] for r in records)
        monitors.append([[r[m] for m in METRICS] for r in records])
        logs.append(
            np.concatenate(
                [
                    np.loadtxt(folder / f"updates/{k:06}.csv", delimiter=",", skiprows=1)
                    for k in range(500, END + 1, 500)
                ]
            )
        )
    if not all(d == draws[0] for d in draws) or not all(c == common[0] for c in common[:4]):
        raise ValueError("Changed draws, initialization, scales or settings")
    for key in ("updates", "warmup", "select_at"):
        common[0]["settings"].pop(key)
    if common[-1] != common[0] or len(set(checkpoints)) != len(checkpoints):
        raise ValueError("Short control identity or repeated checkpoint")
    log = np.stack(logs)
    if log.shape != (5, END, 5) or not np.isfinite(log).all():
        raise ValueError("Unexpected update log")
    steps = np.arange(1, END + 1)
    if not ((log[:, :, 0] == steps) & (log[:, :, 1] == 4 * steps)).all():
        raise ValueError("Nonconsecutive updates")
    if not (log[:4, :, 4] == log[0, :, 4]).all():
        raise ValueError("Mismatched 1.6M learning rates")
    scores = np.array(monitors)
    spread = 100 * (scores[1:4].max(0) / scores[1:4].min(0) - 1)
    print("metrics", METRICS)
    print("median / max spread (%)", np.round([np.median(spread, axis=0), spread.max(0)], 2))
    for j in (0, 4):
        print("monitor wins vs", RUNS[j], (scores[1:4] < scores[j]).sum(1))
    ratios, overlap = tails(log[:, :, 3])
    print("runs", RUNS)
    print("first losses and gradient norms", log[:, 0, 2:4])
    print("median p99 / p50 and p99.9 / p50", ratios.round(3))
    print("top 1% overlap (%)", (100 * overlap).round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs=5, help=f"Verified evidence folders: {RUNS}")
    audit(parser.parse_args().folders)
