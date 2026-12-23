"""Small paired readouts. Train only on E9 pilot origins, never on a transfer case."""

import numpy as np
import torch
from torch import nn

from .dataset import ORIGINS, PAST, TRAIN
from .probe import PENALTY, SEEDS, STEPS, Block, batches


def history(x, length=PAST, delay=0):
    """Gather a causal history ending at each origin minus delay, without wrapping."""
    t = ORIGINS[:, None] + np.arange(1 - length, 1) - delay
    if length < 1 or delay < 0 or t.min() < 0 or t.max() >= x.shape[1]:
        raise ValueError("Missing history")
    return x[:, t]


def standard(x):
    """One scale per observed column, over simulation, origin and time in the pilot."""
    m = x[:TRAIN].mean((0, 1, 2))
    s = x[:TRAIN].std((0, 1, 2))
    if np.any(s <= 0) or not np.isfinite(x).all():
        raise ValueError("Degenerate feature")
    return (x - m) / s


def repeated(x):
    return np.broadcast_to(x[:, :, None, :], (len(x), len(ORIGINS), PAST, x.shape[-1]))


def controls(roster):
    a = np.array([[r.delta, r.power] for r in roster])
    return repeated(np.broadcast_to(a[:, None, :], (len(a), len(ORIGINS), 2)))


def ridge(features, train, columns):
    """Fixed penalty across views, so adding columns does not shrink the original ones more."""
    x = features.reshape(len(features), -1)
    x = x[:, np.any(x[: len(train)] != 0, axis=0)]
    mu = x[: len(train)].mean(0)
    x = x - mu
    a = x[: len(train)]
    scale = a.std(0)
    if np.any(scale <= 0):
        raise ValueError("Constant active column")
    x /= scale
    gram = a.T @ a / len(train) + np.eye(x.shape[1]) * PENALTY * columns
    bias = train.mean(0)
    return x @ np.linalg.solve(gram, a.T @ (train - bias) / len(train)) + bias


def neural(x, train, seed, check):
    torch.manual_seed(seed)
    encoder = nn.Sequential(nn.Linear(x.shape[-1], 32), Block(), Block())
    head = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, train.shape[-1]))
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *head.parameters()], lr=1e-3, weight_decay=0.01
    )
    inputs = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(train, dtype=torch.float32)
    order = batches(seed)
    if order.max() >= len(train):
        raise ValueError("Draw outside pilot")
    for i, ids in enumerate(torch.from_numpy(order)):
        if i % 128 == 0:
            check()
        optimizer.param_groups[0]["lr"] = 1e-3 * (0.55 + 0.45 * np.cos(np.pi * i / (STEPS - 1)))
        optimizer.zero_grad(set_to_none=True)
        loss = (head(encoder(inputs[ids])[:, -1]) - y[ids]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite probe loss")
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        return torch.cat([head(encoder(b)[:, -1]) for b in inputs.split(128)]).numpy().astype(float)


def fit(x, target, columns, check, *, seeds=SEEDS):
    if x.shape[:3] != (len(target), len(ORIGINS), PAST) or target.shape[1] != len(ORIGINS):
        raise ValueError("Mismatched support")
    train = target[:TRAIN].reshape(TRAIN * len(ORIGINS), -1)
    mu, sigma = train.mean(0), train.std(0)
    if np.any(sigma <= 0):
        raise ValueError("Constant target")
    y = (train - mu) / sigma
    x = x.reshape(-1, PAST, x.shape[-1])
    check()
    result = {"ridge": [ridge(x, y, columns)]}
    if seeds:
        result["transformer"] = [neural(x, y, seed, check) for seed in seeds]
    for k, v in result.items():
        values = (mu + np.stack(v) * sigma).reshape(len(v), *target.shape)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite prediction")
        yield k, values


def roc(y, pred, threshold):
    """Most true positives attainable by a threshold with at most 5% false positives. Ties stay together."""
    mask = y > threshold
    pos = int(mask.sum())
    neg = mask.size - pos
    if not pos or not neg:
        return None
    # Strictly exceed the (floor(.05*neg)+1)th largest negative-case prediction.
    cutoff = np.sort(pred[:, ~mask], axis=1)[:, -1 - neg // 20]
    return float((pred[:, mask] > cutoff[:, None]).mean())


def centered(x):
    return x - x.mean(-1, keepdims=True)


def error(y, p):
    """One target; p axes are seed, run, origin. Per-run loss, not an ensemble."""
    e = p - y
    return np.mean(e**2, axis=(0, 2)), np.mean(centered(e) ** 2, axis=(0, 2))


def score(y, p, train):
    mse, within = error(y, p)
    threshold = float(np.quantile(train, 0.9))
    tail = y > threshold
    return {
        "rmse": np.sqrt(mse.mean()),
        "mae": abs(p - y).mean(),
        "bias": (p - y).mean(),
        "skill": 1 - mse.mean() / np.mean((y - train.mean()) ** 2),
        "within": 1 - within.mean() / np.mean(centered(y) ** 2),
        "threshold": threshold,
        "events": int(tail.sum()),
        "tail_mae": abs(p[:, tail] - y[tail]).mean() if tail.any() else None,
        "recall_5pct": roc(y, p, threshold),
    }


def compare(y, a, b, roster):
    """B relative to A; positive means B has smaller error."""
    left, right = error(y, a), error(y, b)

    def reduction(u, v):
        return 1 - np.mean(v**2) / np.mean(u**2)

    first, second = a - y, b - y
    row = {}
    for k, (u, v) in enumerate(zip(left, right, strict=True)):
        suffix = "_centered" if k else ""
        row["gain" + suffix] = 1 - v.mean() / u.mean()
        row["wins" + suffix] = int((v < u).sum())
    seed = 1 - (second**2).mean((1, 2)) / (first**2).mean((1, 2))
    row.update(
        sparse=reduction(first[..., ::25], second[..., ::25]),
        seed_min=seed.min(),
        seed_max=seed.max(),
    )
    for k, vals in [
        ("k", [r.kappa for r in roster]),
        ("MW", [r.power for r in roster]),
        ("sign", [np.sign(r.delta) for r in roster]),
    ]:
        for value in sorted(set(vals)):
            sel = np.asarray(vals) == value
            for i, (u, v) in enumerate(zip(left, right, strict=True)):
                row[f"{k}{value:g}" + ("_centered" if i else "")] = (
                    1 - v[sel].mean() / u[sel].mean()
                )
    return row
