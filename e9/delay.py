"""Time ordering, not a predictor. A positive offset means the ring follows G12."""

import argparse
from pathlib import Path

import numpy as np
from forecast.exports import cohort
from freerun import inputs, setup

from .dataset import CELLS, CENTER, LABELS, ORIGINS, ROSTER, TRAIN, load
from .score import pearson, write

OFFSETS = np.arange(-24, 25)
LAGS = {"v_rms": {10: -8, 16: 14, 19: 30, 26: 40}, "ni_rms": {16: 12, 19: 16, 26: 22}}


def reference(path):
    with np.load(path, allow_pickle=False) as z:
        if list(z["ix"]) != [5, 12, 26] or int(z["iz"]) != 8:
            raise ValueError("Wrong E0 radii")
        n, v, w = z["moment9"][:, 1].astype(float), z["exb_x"].astype(float), z["weight"]
        dn = n - np.sum(w * n, axis=2, keepdims=True)
        dv = v - np.sum(w * v, axis=2, keepdims=True)
        return {
            "flux": np.sum(dn[:, 1] * dv[:, 1] * w[1], axis=1) / 1e20,
            "ni_rms": np.sqrt(np.sum(w[2] * dn[:, 2] ** 2, axis=1)),
            "v_rms": np.sqrt(np.sum(w[2] * dv[:, 2] ** 2, axis=1)),
        }


def curve(rings, flux, *, anchor_flux=False):
    if rings.shape[:2] != flux.shape or flux.shape[1] != 200:
        raise ValueError("Need 200 aligned frames")
    # Use the same anchor indices for both time directions, never cyclic shifts.
    result = []
    for k in OFFSETS:
        i = ORIGINS + k if anchor_flux else ORIGINS
        j = ORIGINS if anchor_flux else ORIGINS - k
        result.append(pearson(rings[:, i], flux[:, j, None]))
    return np.stack(result)


def detrend(x):
    """Remove a separate affine time trend per run for association checks, never forecasting."""
    t = np.arange(x.shape[1], dtype=float)
    t -= t.mean()
    return x - x.mean(1, keepdims=True) - np.outer(x @ t, t) / (t @ t)


def compare(panel, name, cells, rings, flux):
    curves = curve(rings, flux)
    other = curve(rings, flux, anchor_flux=True)
    rows, fixed = [], []
    for j, cell in enumerate(cells):
        for k, r in zip(OFFSETS, curves, strict=True):
            rows.append(
                {
                    "panel": panel,
                    "field": name,
                    "cell": cell,
                    "delay_us": k * 2,
                    "mean_r": r[:, j].mean(),
                    "positive": int((r[:, j] > 0).sum()),
                    "runs": len(flux),
                }
            )
        if cell in LAGS[name]:
            delay = LAGS[name][cell]
            index = list(2 * OFFSETS).index(delay)
            forward, reverse = curves[index, :, j], curves[-1 - index, :, j]
            alt = other[index, :, j] - other[-1 - index, :, j]
            diff = forward - reverse
            flat_a, flat_b = detrend(rings[:, :, j]), detrend(flux)
            k = delay // 2
            flat = pearson(flat_a[:, ORIGINS], flat_b[:, ORIGINS - k]) - pearson(
                flat_a[:, ORIGINS], flat_b[:, ORIGINS + k]
            )
            fixed.append(
                {
                    "panel": panel,
                    "field": name,
                    "cell": cell,
                    "delay_us": delay,
                    "runs": len(flux),
                    "forward": forward.mean(),
                    "reverse": reverse.mean(),
                    "difference": diff.mean(),
                    "wins": int((diff > 0).sum()),
                    "alternate_difference": alt.mean(),
                    "alternate_wins": int((alt > 0).sum()),
                    "detrended_difference": flat.mean(),
                    "detrended_wins": int((flat > 0).sum()),
                    "k1.2": diff[:8].mean() if panel == "validation" else None,
                    "k1.8": diff[8:].mean() if panel == "validation" else None,
                }
            )
    return rows, fixed


def main(root, panel_dir, dest):
    setup.frozen()
    base = root / "h1/receipts"
    inputs.prepare(base)
    data, _ = load(panel_dir)
    records = data["rings"]
    more = [c for c in cohort("train32") if c not in cohort("pilot")]
    if len(more) != 24 or len({*ROSTER, *more}) != 48:
        raise ValueError("Unexpected additional training support")
    ref = [reference(base / c.prefix / "reference.npz") for c in (*ROSTER, *more)]
    extra = {k: np.stack([r[k] for r in ref]) for k in ref[0]}
    for label, idx in [("flux", CENTER), ("ni_rms", 25), ("v_rms", 25)]:
        feature = "turbulent" if label == "flux" else label
        np.testing.assert_allclose(
            extra[label][: len(ROSTER)],
            records[:, :, idx, LABELS.index(feature)],
            rtol=2e-8,
            atol=1e-8,
        )
    results, table = [], []
    for name in LAGS:
        for panel, cut in [
            ("pilot", slice(0, TRAIN)),
            ("validation", slice(TRAIN, len(ROSTER))),
            ("other_train", slice(len(ROSTER), None)),
        ]:
            distant = panel == "other_train"
            cells = [26] if distant else CELLS
            a = extra[name][cut, :, None] if distant else records[cut, :, :, LABELS.index(name)]
            rows, fixed = compare(panel, name, cells, a, extra["flux"][cut])
            results.extend(rows)
            table.extend(fixed)
    write(dest / "delays.csv", results)
    write(dest / "direction.csv", table)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("panel_dir", type=Path)
    cli.add_argument("dest", type=Path)
    main(**vars(cli.parse_args()))
