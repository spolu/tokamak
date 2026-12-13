"""Training-only sufficient statistics for the two M-1 magnetic references.

On the data host, pipe stdout to a private .npz file. No GPU or report labels required.
"""

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

TRAIN = Path("artifacts/runs/m/payload/train")
PENALTY = 1e-4


def features(x):
    """Same current-bin standardized readings and availability as the network; intercept last."""
    if x.ndim != 2 or np.isinf(x).any():
        raise ValueError("Invalid sensor rows")
    return np.column_stack((np.nan_to_num(x).astype(float), np.isfinite(x), np.ones(len(x))))


def moments(x, y):
    if not len(x) or len(x) != len(y) or not np.isfinite(y).all():
        raise ValueError("Invalid labels")
    design = features(x)
    return design.T @ design, design.T @ y


def references(xx, xy):
    """OLS intercept alone, and ridge with unpenalized intercept. No validation tuning."""
    n = xx[-1, -1]
    if (
        n < 1
        or not np.isfinite(n)
        or not np.isfinite(xy).all()
        or not np.isfinite(xx).all()
        or not np.allclose(xx, xx.T)
        or len(xy) != len(xx)
    ):
        raise ValueError("Invalid moments")
    regularizer = np.eye(len(xx)) * n * PENALTY
    regularizer[-1, -1] = 0
    return xy[-1] / n, np.linalg.solve(xx + regularizer, xy)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract():
    cert = json.loads((TRAIN / "summary.json").read_text())
    source = TRAIN / "train.npz"
    transform = TRAIN / "stats.npz"
    info = cert["splits"]["train"]
    if (
        cert["stage"] != "train"
        or digest(source) != info["sha256"]
        or digest(transform) != cert["stats_sha256"]
    ):
        raise ValueError("Unverified training data")
    with np.load(source) as d, np.load(transform) as stats:
        ids = d["map_index"][:, -1]
        keep = ids > 0
        selected = ids[keep]
        if (
            len(ids) != 56410
            or info["labeled_origins"] != len(selected)
            or len(selected) != 42002
            or len(np.unique(d["shot"])) != 5641
        ):
            raise ValueError("Changed origin support")
        raw = d["sensors"][keep, -1]
        x = ((raw - stats["sensor_mean"]) / stats["sensor_std"]).astype("f4")
        x[:, ~stats["sensor_use"]] = np.nan
        # The 256 basis vectors and three geometry coordinates use physical units.
        field = d["field"][selected].reshape(len(x), -1)
        projected = field.astype(float) @ stats["basis"].astype(float).T
        y = np.column_stack((projected, d["geometry"][selected]))
        xx, xy = moments(x, y)
    return {"xx": xx, "xy": xy, "train_sha256": info["sha256"], "stats_sha256": cert["stats_sha256"]}


def load(path):
    cert = json.loads((TRAIN / "summary.json").read_text())
    with np.load(path) as arrays:
        xx, xy = arrays["xx"], arrays["xy"]
        if (
            set(arrays.files) != {"xx", "xy", "train_sha256", "stats_sha256"}
            or arrays["train_sha256"].item() != cert["splits"]["train"]["sha256"]
            or arrays["stats_sha256"].item() != cert["stats_sha256"]
            or xx.shape != (231, 231)
            or xy.shape != (231, 259)
            or xx[-1, -1] != cert["splits"]["train"]["labeled_origins"]
        ):
            raise ValueError("Wrong baseline sample or transforms")
    return references(xx, xy)


if __name__ == "__main__":
    result = io.BytesIO()
    np.savez(result, **extract())
    payload = result.getvalue()
    print(hashlib.sha256(payload).hexdigest(), file=sys.stderr)
    sys.stdout.buffer.write(payload)
