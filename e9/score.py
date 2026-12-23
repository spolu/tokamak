"""Score paired Gkeyll windows, with no tuning on the transfer panel."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest

from .dataset import CELLS, LABELS, ORIGINS, ROSTER, STEPS, TARGETS, TRAIN, load
from .probe import SEEDS, batches
from .views import VIEWS, simple

VALID = ROSTER[TRAIN:]
SUBSETS = {
    "all": np.arange(len(VALID)),
    "k1.2": np.flatnonzero([c.kappa == 1.2 for c in VALID]),
    "k1.8": np.flatnonzero([c.kappa == 1.8 for c in VALID]),
    "negative": np.flatnonzero([c.delta < 0 for c in VALID]),
    "positive": np.flatnonzero([c.delta > 0 for c in VALID]),
    **{f"{p:g}MW": np.flatnonzero([c.power == p for c in VALID]) for p in (0.1, 0.5, 1, 5)},
}
PAIRS = (
    ("A", "B"),
    ("A", "C"),
    ("A", "D"),
    ("A", "E"),
    ("A", "F"),
    ("F0", "F"),
    ("F", "F2"),
    ("F", "F4"),
    ("F", "F8"),
    ("F", "Fall"),
    ("F", "Ffar"),
    ("F", "R0"),
    ("R0", "R"),
    ("R", "R10"),
    ("R", "R14"),
    ("R", "Near"),
    ("R", "Far"),
    ("Near", "Both"),
    ("Stale", "Both"),
    ("R", "Power"),
    ("R", "G3D"),
    ("speed12", "speed10"),
    ("speed14", "speed10"),
    ("delayed10", "speed10"),
    ("carrier12", "carrier10"),
    ("carrier14", "carrier10"),
    ("speed10", "carrier10"),
)


def write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: f"{x:.9g}" if isinstance(x, (float, np.floating)) else x
                    for k, x in row.items()
                }
            )


def pearson(x, y):
    """One Pearson coefficient per run. Centering is for analysis, never an input."""
    a = x - x.mean(1, keepdims=True)
    b = y - y.mean(1, keepdims=True)
    den = np.sqrt((a**2).sum(1) * (b**2).sum(1))
    if np.any(den == 0):
        raise ValueError("Undefined correlation")
    return (a * b).sum(1) / den


def correlations(data):
    rows = []
    for group, sl in [("pilot", slice(0, TRAIN)), ("validation", slice(TRAIN, None))]:
        for k in ("v_rms", "ni_rms", "ni", "Te", "turbulent"):
            a = data["rings"][sl, :, :, LABELS.index(k)]
            for i, h in enumerate(STEPS):
                y = data["target"][sl, :, i, 0]
                for lag in (0, 1, 2, 3, 5, 10, 20, 40):
                    corr = pearson(a[:, ORIGINS - lag], y[..., None])
                    for j, cell in enumerate(CELLS):
                        rows.append(
                            {
                                "panel": group,
                                "horizon_us": h * 2,
                                "lag_us": lag * 2,
                                "field": k,
                                "cell": cell,
                                "r_mean": corr[:, j].mean(),
                                "positive": int((corr[:, j] > 0).sum()),
                                "runs": len(y),
                            }
                        )
    return rows


def predictions(data, info, root):
    record = json.loads((root / "done.json").read_bytes())
    orders = {str(s): hashlib.sha256(batches(s).astype("<i8").tobytes()).hexdigest() for s in SEEDS}
    if (
        record["panel"] != info["panel"]
        or set(record["files"]) != set(VIEWS)
        or record["orders"] != orders
    ):
        raise ValueError("Mismatched training data or draws")
    y = data["target"]
    mean = y[:TRAIN].mean((0, 1))
    result = {
        ("baseline", "mean"): np.broadcast_to(mean, y[None, TRAIN:].shape),
        ("baseline", "repeat"): data["past"][None, TRAIN:, :, :3],
        ("baseline", "trailing100"): np.broadcast_to(
            data["past"][None, TRAIN:, :, 3:4], y[None, TRAIN:].shape
        ),
    }
    formulas = {}
    for name, f, params in simple(data):
        result["affine", name] = f[None, TRAIN:, ..., None]
        formulas[name] = params
    for view in VIEWS:
        path = root / (view + ".npy")
        if digest(path) != record["files"][view]:
            raise ValueError("Changed predictions")
        v = np.load(path, allow_pickle=False)
        if v.shape != (1 + len(SEEDS), *y.shape) or not np.isfinite(v).all():
            raise ValueError("Incomplete scores")
        result["ridge", view] = v[:1, TRAIN:]
        result["transformer", view] = v[1:, TRAIN:]
    return result, formulas


def metric(y, pred, mean, threshold, past):
    """Score each forecast before seed averaging, never an ensemble."""
    err = pred - y
    sy = y - y.mean(1, keepdims=True)
    within = err - err.mean(-1, keepdims=True)
    big = y > threshold
    reversed_sign = y * past < 0
    return {
        "runs": len(y),
        "origins": y.size,
        "seeds": len(pred),
        "rmse": np.sqrt(np.mean(err**2)),
        "mae": np.mean(abs(err)),
        "bias": err.mean(),
        "skill": 1 - np.mean(err**2) / np.mean((y - mean) ** 2),
        "within": 1 - np.mean(within**2) / np.mean(sy**2),
        "bursts": int(big.sum()),
        "burst_mae": np.mean(abs(err[:, big])) if big.any() else None,
        "recall": (pred[:, big] > threshold).mean() if big.any() else None,
        "false_positive": (pred[:, ~big] > threshold).mean() if (~big).any() else None,
        "reversals": int(reversed_sign.sum()),
        "reversal_mae": np.mean(abs(err[:, reversed_sign])) if reversed_sign.any() else None,
        "reversal_sign": (pred[:, reversed_sign] * y[reversed_sign] > 0).mean()
        if reversed_sign.any()
        else None,
        "seed_rmse_min": np.sqrt(np.mean(err**2, axis=(1, 2))).min(),
        "seed_rmse_max": np.sqrt(np.mean(err**2, axis=(1, 2))).max(),
    }


def contrast(y, a, b):
    # Positive means b reduces squared error. Preserve each run, group and seed.
    left, right = (a - y) ** 2, (b - y) ** 2
    out = {}
    for name, idx in SUBSETS.items():
        first, second = left[:, idx], right[:, idx]
        out[name] = 1 - second.mean() / first.mean()
    by_seed = 1 - right.mean((1, 2)) / left.mean((1, 2))
    out.update(
        wins=int((right.mean((0, 2)) < left.mean((0, 2))).sum()),
        seed_min=by_seed.min(),
        seed_max=by_seed.max(),
        nonoverlap=1 - right[..., ::25].mean() / left[..., ::25].mean(),
    )
    return out


def tables(data, pred):
    scores, cases, pairs = [], [], []
    for label, target in enumerate(TARGETS):
        for j, h in enumerate(STEPS):
            ref = data["target"][:TRAIN, :, j, label]
            y = data["target"][TRAIN:, :, j, label]
            old = data["past"][TRAIN:, :, j, label]
            threshold = np.quantile(ref, 0.90)
            head = {"target": target, "horizon_us": 2 * h}
            for (method, name), array in pred.items():
                if label >= array.shape[-1]:
                    continue
                p = array[..., j, label]
                key = {**head, "method": method, "view": name}
                for tag, idx in SUBSETS.items():
                    rows = metric(y[idx], p[:, idx], ref.mean(), threshold, old[idx])
                    scores.append({**key, "subset": tag, "threshold": threshold, **rows})
                sampled = metric(y[:, ::25], p[..., ::25], ref.mean(), threshold, old[:, ::25])
                scores.append({**key, "subset": "nonoverlap", "threshold": threshold, **sampled})
                for i, case in enumerate(VALID):
                    err = p[:, i] - y[i]
                    cases.append(
                        {
                            **key,
                            "run": case.sid,
                            "rmse": np.sqrt(np.mean(err**2)),
                            "mae": np.mean(abs(err)),
                            "bias": err.mean(),
                        }
                    )
            for method in ("affine", "ridge", "transformer"):
                for left, right in PAIRS:
                    if (method, left) not in pred or label >= pred[method, left].shape[-1]:
                        continue
                    delta = contrast(
                        y, pred[method, left][..., j, label], pred[method, right][..., j, label]
                    )
                    pairs.append({**head, "method": method, "base": left, "added": right, **delta})
    return scores, cases, pairs


def main(root, dest):
    data, info = load(root / "data")
    pred, formulas = predictions(data, info, root / "probes")
    scores, cases, pairs = tables(data, pred)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, rows in [
        ("scores", scores),
        ("runs", cases),
        ("contrasts", pairs),
        ("lags", correlations(data)),
    ]:
        write(dest / f"{name}.csv", rows)
    with (dest / "diagnostics.json").open("x") as f:
        json.dump(
            {"full": info["full"], "cases": info["cases"], "rules": formulas},
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    main(**vars(cli.parse_args()))
