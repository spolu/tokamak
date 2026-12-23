"""Recover ridge D in 15 physical coordinates and delay selected inputs without refitting."""

import argparse
import json
from pathlib import Path

import numpy as np

from .dataset import AMPLITUDES, CENTER, ORIGINS, PAST, PROFILES, ROSTER, STEPS, TRAIN, guard, load
from .probe import PENALTY
from .score import contrast, predictions, write

NAMES = (*PROFILES, *("d_" + p for p in PROFILES), *AMPLITUDES, "delta")
GROUPS = {
    "all_amplitudes": slice(8, 14),
    "densities": slice(8, 10),
    "temperatures": slice(10, 12),
    "electric": slice(12, 14),
    "potential": slice(12, 13),
    "radial_velocity": slice(13, 14),
    "profiles_and_gradients": slice(0, 8),
}


def physical(rings, dx):
    central = rings[:, :, CENTER]
    diff = (rings[:, :, CENTER + 1, :4] - rings[:, :, CENTER - 1, :4]) / (2 * dx)
    delta = np.broadcast_to(
        np.array([c.delta for c in ROSTER])[:, None, None], central[..., :1].shape
    )
    return np.concatenate((central[..., :4], diff, central[..., 4:10], delta), axis=-1)


def recover(x, y):
    """Independent normal equations. Collapse four identical delta columns into one."""
    mu, sigma = x.mean(0), x.std(0)
    z = (x - mu) / sigma
    # 14 dynamic columns at sqrt(width/14); four copies of delta at sqrt(width/10).
    # Unit total training variance then gives the effective penalty per coefficient.
    weights = np.array([1 / (len(NAMES) - 1)] * (len(NAMES) - 1) + [PAST / 10])
    penalty = PENALTY * np.diag(weights.sum() / weights)
    bias = y.mean(0)
    beta = np.linalg.solve(z.T @ z / len(x) + penalty, z.T @ (y - bias) / len(x))
    return mu, sigma, bias, beta


def main(root, dest):
    guard(root, dest)
    data, info = load(root / "data")
    pred, _ = predictions(data, info, root / "probes")
    dx = np.array([c["dx_mm"] for c in info["cases"].values()]) / 1000
    np.testing.assert_allclose(dx, 0.12 / 36, rtol=1e-10)
    x = physical(data["rings"], dx[0])
    y = data["target"][..., 0]
    mu, sigma, bias, beta = recover(
        x[:TRAIN, ORIGINS].reshape(-1, len(NAMES)), y[:TRAIN].reshape(-1, len(STEPS))
    )
    contributions = (x[TRAIN:] - mu)[..., None] / sigma[:, None] * beta
    current = contributions[:, ORIGINS]
    est = bias + current.sum(2)
    original = pred["ridge", "D"][0, ..., 0]
    error = float(abs(est - original).max())
    np.testing.assert_allclose(est, original, atol=2e-6, rtol=0)
    difference = contributions[:, ORIGINS - 40] - current
    report = {
        "target": "G / 1e20",
        "horizons_us": [h * 2 for h in STEPS],
        "intercept": bias.tolist(),
        "max_abs_reconstruction_error": error,
        "inputs": {
            name: {"mean": m, "std": s, "coefficient": b.tolist()}
            for name, m, s, b in zip(NAMES, mu, sigma, beta, strict=True)
        },
    }
    rows = []
    for name, group in GROUPS.items():
        stale = est + difference[:, :, group].sum(2)
        for j, h in enumerate(STEPS):
            target = y[TRAIN:, :, j]
            control = stale[..., j]
            row = contrast(target, control[None], est[None, ..., j])
            rows.append(
                {
                    "delayed": name,
                    "horizon_us": 2 * h,
                    "stale_rmse": np.sqrt(np.mean((control - target) ** 2)),
                    "current_rmse": np.sqrt(np.mean((est[..., j] - target) ** 2)),
                    **row,
                }
            )
    write(dest / "stale.csv", rows)
    with (dest / "local.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    main(**vars(cli.parse_args()))
