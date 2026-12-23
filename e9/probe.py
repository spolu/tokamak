"""Small, paired causal regressions for E9. No fitting on validation, no training infrastructure."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from forecast.exports import digest
from forecast.model import AxisAttention
from torch import nn

from .dataset import ORIGINS, PAST, TRAIN, guard, load
from .views import VIEWS, WIDTH, inputs

SEEDS = (17, 18, 19)
STEPS = 512
BATCH = 4
PENALTY = 0.05


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.time = AxisAttention(32, 4, temporal=True, history=PAST)
        self.ff = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, x):
        x = x + self.time(self.norm(x), 1)
        return x + self.ff(x)


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WIDTH + 2, 32), Block(), Block())
        self.readout = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 9))

    def forward(self, x):
        return self.readout(self.net(x)[:, -1])


def ridge(features, labels):
    """Normalize to unit mean squared norm, fit an unpenalized intercept."""
    n = len(labels)
    x = features.reshape(len(features), -1)
    x = x[:, np.any(x[:n] != 0, axis=0)].astype(float)
    x -= x[:n].mean(axis=0)
    x /= np.sqrt(np.mean(np.sum(x[:n] ** 2, axis=1)))
    y = labels - labels.mean(0)
    a = x[:n]
    gram = a @ a.T if n < a.shape[1] else a.T @ a
    gram.flat[:: len(gram) + 1] += n * PENALTY
    if n < a.shape[1]:
        coef = a.T @ np.linalg.solve(gram, y)
    else:
        coef = np.linalg.solve(gram, a.T @ y)
    return x @ coef + labels.mean(0)


def batches(seed):
    rng = np.random.default_rng(seed)
    return np.array(
        [
            rng.integers(TRAIN, size=BATCH) * len(ORIGINS) + rng.integers(len(ORIGINS), size=BATCH)
            for _ in range(STEPS)
        ]
    )


def predict(features, labels, seed, check):
    torch.manual_seed(seed)
    net = Probe()
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    order = batches(seed)
    x = torch.from_numpy(features)
    y = torch.as_tensor(labels, dtype=torch.float32)
    if len(labels) != TRAIN * len(ORIGINS) or order.max() >= len(labels):
        raise ValueError("Bad support")
    for i, ids in enumerate(torch.from_numpy(order)):
        if i % 128 == 0:
            check()
        optimizer.param_groups[0]["lr"] = 1e-3 * (0.55 + 0.45 * np.cos(np.pi * i / (STEPS - 1)))
        optimizer.zero_grad(set_to_none=True)
        error = net(x[ids]) - y[ids]
        loss = error.square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Diverged")
        loss.backward()
        optimizer.step()
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(piece) for piece in x.split(128)]).numpy().astype(float)


def fit(root, out):
    torch.set_num_threads(1)
    guard(root, out)
    data, receipt = load(root)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    n = TRAIN * len(ORIGINS)
    labels = data["target"][:TRAIN].reshape(n, 9)
    mu, sigma = labels.mean(0), labels.std(0)
    y = (labels - mu) / sigma
    evidence = {
        "panel": receipt["panel"],
        "parameters": sum(p.numel() for p in Probe().parameters()),
        "orders": {
            str(s): hashlib.sha256(batches(s).astype("<i8").tobytes()).hexdigest() for s in SEEDS
        },
        "files": {},
    }
    start = time.monotonic()
    for name in VIEWS:
        guard(root, out)
        x = inputs(data, name).reshape(-1, PAST, WIDTH + 2)
        pred = [ridge(x, y)]
        for seed in SEEDS:
            pred.append(predict(x, y, seed, lambda: guard(root, out)))
        result = (mu + sigma * np.stack(pred)).reshape(len(pred), *data["target"].shape)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite forecast")
        path = out / (name + ".npy")
        with path.open("xb") as f:
            np.save(f, result, allow_pickle=False)
        evidence["files"][name] = digest(path)
        print(name, "finished", round(time.monotonic() - start, 2), flush=True)
        del x
    with (out / "done.json").open("x") as f:
        json.dump(evidence, f, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    fit(**vars(cli.parse_args()))
