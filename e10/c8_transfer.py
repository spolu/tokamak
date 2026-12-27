"""E10: score fixed pilot readouts of next changes across the other validation powers."""

import numpy as np
from forecast import data

from . import c8_heads as hd
from . import c8_kinetic as kn

# Specified after the 1 MW screen. No further head search.
DENSITY = hd.NAMES.index("B2.H11")
CANDIDATES = ((DENSITY, 0), (hd.NAMES.index("B3.H07"), 2), (hd.NAMES.index("B3.H09"), 8))
NEXT = kn.Y[-8 * len(data.FIELDS) :]
SCORES = ("power", "X", "HS", "HS_D", "HS_shift", "candidate", "cut")


def fit(folder):
    g, shift = 0, 0
    for _, gram, offset, _ in kn.load(folder, "pilot"):
        g += gram
        shift += offset
    hs = kn.VIEWS["HS"]
    all_features = np.r_[hs, kn.DELTA]
    models = {
        "X": kn.ridge(g, kn.X, NEXT),
        "HS": kn.ridge(g, hs, NEXT),
        "HS_D": kn.ridge(g, all_features, NEXT),
        "HS_shift": kn.ridge(kn.replace_cross(g, shift), all_features, NEXT),
    }
    for h, f in CANDIDATES:
        models[h] = kn.ridge(g, np.r_[kn.X, kn.head(h)], NEXT[8 * f : 8 * (f + 1)])
    chosen = {
        "h": DENSITY,
        "k": kn.LABELS.index("next_2us_elc_M0"),
        "direction": models[DENSITY],
        "expected": kn.ridge(g, kn.X, kn.head(DENSITY)),
    }
    return chosen, models


def predictions(models, x, history, delta, spatial, change):
    """The future is not an argument. Keep score layout parallel across fields."""
    old = kn.center(kn.patch(history[:-1].reshape(-1, *data.GRID)))
    hs = np.c_[x, old, kn.center(spatial)]
    d = kn.center(delta)
    shifted = np.roll(d.reshape(*hd.GRID, kn.ND), 6, axis=1).reshape(d.shape)
    current = x @ models["X"]
    candidate = current.copy()
    for h, f in CANDIDATES:
        candidate[:, 8 * f : 8 * (f + 1)] = np.c_[x, kn.center(delta[:, h])] @ models[h]
    cut = candidate.copy()
    cut[:, :8] -= change @ models[DENSITY][kn.NX :]
    return np.stack(
        [
            np.zeros_like(current),
            current,
            hs @ models["HS"],
            np.c_[hs, d] @ models["HS_D"],
            np.c_[hs, shifted] @ models["HS_shift"],
            candidate,
            cut,
        ]
    )


def score(pred, history, target):
    truth = kn.center(kn.patch(target.astype(float) - history[-1]))
    return np.square(truth - pred).reshape(len(SCORES), hd.PATCHES, len(data.FIELDS), 8).sum((1, 3))
