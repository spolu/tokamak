"""Audit the frozen outward forecasts; post-hoc ridge timing curves and stale groups."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest

from . import paired
from .dataset import ORIGINS, PAST, ROSTER, TRAIN, guard
from .outward import FIELDS, LABELS, LAGS, PANEL, derived, prepare, records, view
from .probe import PENALTY
from .score import write


def mapping(x, y, columns):
    """Independent ridge solution by SVD, with pilot-only scales fixed for all replacements."""
    train = x[:TRAIN].reshape(TRAIN * len(ORIGINS), -1)
    center, sd = train.mean(0), train.std(0)
    sd[sd == 0] = 1
    u, s, vt = np.linalg.svd((train - center) / sd, full_matrices=False)
    truth = y[:TRAIN].reshape(len(train), -1)
    bias = truth.mean(0)
    coeff = vt.T @ (
        (s / (s * s + PENALTY * columns * len(train)))[:, None] * (u.T @ (truth - bias))
    )

    def estimate(z):
        a = z.reshape(len(z), len(ORIGINS), -1)
        return bias + ((a - center) / sd) @ coeff

    return estimate


def main(root, cache, run, dest):
    guard(root, run)
    guard(cache, dest)
    info = json.loads((run / "done.json").read_bytes())
    if info["panel"] != PANEL or set(info["files"]) != {"16.npz", "19.npz", "26.npz"}:
        raise ValueError("Wrong panel")
    sweep, delays = [], []
    for cell, roster, source, outer in records(root, cache):
        path = run / f"{cell}.npz"
        if digest(path) != info["files"][path.name]:
            raise ValueError("Altered forecasts")
        with np.load(path, allow_pickle=False) as rec:
            record = dict(rec)
        base, current, stale, y, _ = prepare(cell, roster, source, outer)
        np.testing.assert_array_equal(y, record["target"])
        # All leads use exactly the same observations and pilot scales as the six fixed tasks.
        targets = np.stack(
            [outer[:, ORIGINS + h, LABELS.index(key)] for key in FIELDS for h in range(1, 26)],
            axis=-1,
        )
        preds = {}
        cols = base.shape[-1] * PAST
        for name in ("A", "B", "C", "D", "OldG", "Rho"):
            x = view(base, current, stale, name)
            predict = mapping(x, targets, cols)
            values = predict(x)
            for i, key in enumerate(FIELDS):
                k = LAGS[key][cell] // 2 - 1 + 25 * i
                np.testing.assert_allclose(
                    values[..., k], record["ridge_" + name][0, ..., i], rtol=1e-10
                )
            preds[name] = values
            if name == "B":
                for label, start, stop in [
                    ("density", 4, 6),
                    ("temperature", 6, 8),
                    ("electric", 8, 10),
                    ("all", 4, 10),
                ]:
                    # No refit. Recompute H after replacing either ion density or radial velocity RMS.
                    a = paired.history(source)
                    a[..., start:stop] = paired.history(source, delay=40)[..., start:stop]
                    raw = paired.history(derived(source)[..., 4:])
                    m, s = raw[:TRAIN].mean((0, 1, 2)), raw[:TRAIN].std((0, 1, 2))
                    alt = (derived(a)[..., 4:] - m) / s
                    preds[label] = predict(view(base, alt, stale, "B"))
        cuts = {"validation": slice(TRAIN, len(ROSTER))}
        if cell == 26:
            cuts["other_train"] = slice(len(ROSTER), None)
        for group, sl in cuts.items():
            for j, key in enumerate(FIELDS):
                for lead in range(1, 26):
                    loc = 25 * j + lead - 1
                    fixed = 2 * lead == LAGS[key][cell]
                    header = {
                        "panel": group,
                        "cell": cell,
                        "field": key,
                        "lead_us": lead * 2,
                        "fixed": fixed,
                    }
                    target = targets[sl, :, loc]
                    errors = {
                        k: paired.error(target, v[None, sl, :, loc]) for k, v in preds.items()
                    }

                    def gain(a, b, i, errors=errors):
                        return 1 - errors[b][i].mean() / errors[a][i].mean()

                    sweep.append(
                        {
                            **header,
                            "B_vs_A": gain("A", "B", 0),
                            "C_vs_B": gain("B", "C", 0),
                            "B_vs_A_centered": gain("A", "B", 1),
                            "C_vs_B_centered": gain("B", "C", 1),
                        }
                    )
                    if fixed:
                        for k in ("density", "temperature", "electric", "all"):
                            delays.append(
                                {
                                    **header,
                                    "delayed": k,
                                    "gain": gain(k, "B", 0),
                                    "gain_centered": gain(k, "B", 1),
                                    "wins": int((errors["B"][0] < errors[k][0]).sum()),
                                }
                            )
    write(dest / "sweep.csv", sweep)
    write(dest / "stale.csv", delays)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "cache", "run", "dest"):
        cli.add_argument(arg, type=Path)
    main(**vars(cli.parse_args()))
