"""One-step moment9 MSE on verified restarts; not a training fit or a validation score."""

import argparse
import json
from pathlib import Path

import numpy as np

from e0.moment9 import FIELDS
from e0.noise import ORIGINS
from e0.noise_score import read_pair, score
from e0.physics import average


def _check(x):
    if (
        x.ndim != 4
        or x.shape[0] != len(FIELDS)
        or not x.size
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite float32 moment9 cell means")


def scales(starts):
    """One population standard deviation per channel, pooling the three archived starts."""
    if set(starts) != set(ORIGINS):
        raise ValueError("Need all three archived starts")
    for x in starts.values():
        _check(x)
    std = np.stack([starts[i] for i in ORIGINS]).std(axis=(0, 2, 3, 4), dtype=np.float64)
    if not np.all(np.isfinite(std) & (std > 0)):
        raise ValueError("Degenerate scale")
    return std


def loss(left, right, std):
    """H=1. Use export precision, float64 arithmetic, and the same scale for both sides."""
    _check(left)
    _check(right)
    std = np.asarray(std, dtype=np.float64)
    if (
        left.shape != right.shape
        or std.shape != (len(FIELDS),)
        or not np.all(np.isfinite(std) & (std > 0))
    ):
        raise ValueError("Mismatched fields or invalid scale")
    # The common training mean cancels. No normalization by the size of the increment.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        delta = left.astype(np.float64) - right
        scaled = delta / std[:, None, None, None]
        mean_y = scaled.mean(axis=2, keepdims=True)
        mse = np.mean(scaled**2, axis=(1, 2, 3))
        return {
            "loss": float(mse.mean()),
            "field_mse": dict(zip(FIELDS, mse.tolist(), strict=True)),
            "mean_y_loss": float(np.mean(mean_y**2)),
            "fluctuation_loss": float(np.mean((scaled - mean_y) ** 2)),
            "different_values": int(np.count_nonzero(delta)),
        }


def compare(archive, branches):
    """Compare within each origin. A missing branch never changes scales or becomes a zero."""
    std = scales({i: pair[0] for i, pair in archive.items()})
    if set(branches) != set(ORIGINS):
        raise ValueError("Need a control at each origin")
    rows = {}
    for i, cases in branches.items():
        if "A" not in cases or not set(cases) <= set("ABC"):
            raise ValueError("Missing or unknown branch")
        start, end = archive[i]
        a0, a1 = cases["A"]
        rows[i] = {"persistence": loss(start, end, std)}
        for label, (x0, x1) in {"archive": archive[i], **cases}.items():
            if label != "A":
                rows[i][f"A/{label}"] = {
                    **loss(a1, x1, std),
                    "initial": loss(a0, x0, std),
                }

    pooled = {}
    for name in ("persistence", "A/archive", "A/B", "A/C"):
        ids = sorted(i for i, row in rows.items() if name in row)
        if not ids:
            continue
        value = float(np.mean([rows[i][name]["loss"] for i in ids]))
        baseline = float(np.mean([rows[i]["persistence"]["loss"] for i in ids]))
        pooled[name] = {
            "origins": ids,
            "loss": value,
            "persistence": baseline,
            "ratio": value / baseline if baseline else None,
        }
    return {
        "normalization": "provisional: archived 00193 frames 25, 125, 550 only; not train32",
        "std": dict(zip(FIELDS, std.tolist(), strict=True)),
        "by_origin": rows,
        "matched_means": pooled,
    }


def report(root):
    """Read only the private planned archive and completed outputs, not live previews."""
    plan = json.loads((root / "inputs/plan.json").read_bytes())
    archive, branches = {}, {}
    for i in ORIGINS:
        (control,) = [c for c in plan["cases"] if (c["origin"], c["branch"]) == (i, "A")]

        def pair(directory, hashes, origin=i, times=control["times_s"]):
            _, raw = read_pair(directory, hashes, origin, times, FIELDS)
            with np.errstate(over="raise", invalid="raise"):
                return tuple(
                    np.stack([average(raw[k][t])[0] for k in FIELDS]).astype("<f4") for t in (0, 1)
                )

        branches[i] = {}
        for label in "ABC":
            directory = root / "runs" / f"{i}-{label}"
            receipt = directory / "reached.json"
            if label != "A" and not receipt.exists():
                continue
            # Reuse the full case, provenance, source, executable, grid and output checks.
            score(root, i, label)
            branches[i][label] = pair(directory, json.loads(receipt.read_bytes())["files"])
        archive[i] = pair(root / "native", plan["sha256"])
    return compare(archive, branches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.root), indent=2, allow_nan=False))
