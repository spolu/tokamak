"""E10-C8-D: pilot-only bounded circular regression on matched spatial modes."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from forecast import exports
from scipy.optimize import minimize

from . import c8
from . import c8_drift as d
from . import c8_heads as hd
from . import c8_phase as ph
from .c8 import require

# γ_closed, γ_SOL, α_e, β_i. The shared γ basis changes both regions together.
FIXED = {
    "measured": (1, 1, 0, 0),
    "legacy": (1.25, 1.25, 0, 0),
    "unit_e": (1, 1, 1, 0),
    "unit_i": (1, 1, 0, 1),
}
FITS = {
    "gain": "g",
    "regional": "cs",
    "electron": "e",
    "ion": "i",
    "pressure": "ei",
    "positive": "ei",
    "joint": "gei",
}
NAMES = (*FIXED, *FITS)
BASIS = {
    "g": (1, 1, 0, 0),
    "c": (1, 0, 0, 0),
    "s": (0, 1, 0, 0),
    "e": (0, 0, 1, 0),
    "i": (0, 0, 0, 1),
}
POWERS = (0.1, 0.5, 1.0, 5.0)
WAVE = 2 * np.pi * np.arange(1, 6) / hd.GRID[1]


def records(folder, group):
    p = folder / group
    m = json.loads((p / "done.json").read_bytes())
    require(
        m["phase"] == d.SOURCE[group]
        and m["axes"] == ph.PILOT
        and tuple(m["positions"]) == ph.positions(group),
        "Changed source",
    )
    yield from hd.records(p, group, ph.positions(group))


def design(profiles):
    e, elc, ion = profiles
    return np.stack(
        (e * (np.arange(18)[:, None] < 6), e * (np.arange(18)[:, None] >= 6), elc, ion), -1
    )


def cross(z, y):
    # Products of target and conjugate initial coefficients. Fold negative frequencies
    # by conjugating their products; their two magnitudes must stay separate.
    a, b = (np.fft.fft(v, axis=-2, norm="ortho") for v in (z, y))
    z = (b * a.conj()).swapaxes(-1, -2)
    pos, neg = z[..., 1:6], z[..., -1:-6:-1]
    return pos + neg.conj(), abs(pos) + abs(neg)


def pilots(folder):
    rows = list(records(folder, "pilot"))
    require(
        [c for c, _, _ in rows] == [c for c in exports.cohort("pilot") for _ in hd.POSITIONS],
        "Pilot rows only",
    )
    x = np.stack([design(r["d"]) for _, _, r in rows]).reshape(8, -1, 4)
    a, w = cross(*(np.stack([r[key][0] for _, _, r in rows]) for key in ("now", "label")))
    a = a.reshape(8, -1, 5)
    w = w.reshape(a.shape)
    normal = (w - a.real).sum((1, 2))[:, None, None]
    require(np.all(normal > 0), "Zero modal error")
    return x, a / normal, w / normal, np.mean([r["d"] for _, _, r in rows], axis=0)


def objective(x, a, wtotal, b):
    angle = np.einsum("ij,j->i", x, b)[:, None] * WAVE
    z = a * np.exp(1j * angle)
    loss = wtotal - z.real.sum()
    gradient = np.einsum("nk,k,nj->j", z.imag, WAVE, x, optimize=True)
    return float(loss), gradient


def estimate(x, a, w, method):
    n = len(x)
    obs = x.reshape(-1, 4)
    c = a.reshape(-1, 5) / n
    mass = w.sum() / n
    keys = FITS[method]
    mapping = np.stack([BASIS[k] for k in keys], axis=1).astype(float)
    bias = np.array([0.0, 0.0, 0.0, 0.0]) if keys[0] in "gc" else np.array([1.0, 1.0, 0.0, 0.0])
    bounds = [(0.0, 2.0) if k in "gcs" or method == "positive" else (-2.0, 2.0) for k in keys]
    seeds = [
        (0.5, 1.0, 1.5)
        if k in "gcs"
        else ((0.0, 0.5, 1.0) if method == "positive" else (-1.0, 0.0, 1.0))
        for k in keys
    ]

    def fun(t):
        loss, gradient = objective(obs, c, mass, bias + mapping @ t)
        return loss, mapping.T @ gradient

    candidates = []
    for t in itertools.product(*seeds):
        result = minimize(
            fun,
            np.array(t),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"gtol": 1e-8, "ftol": 1e-13, "maxiter": 150, "maxls": 50},
        )
        require(result.success and np.isfinite(result.fun), "Unresolved coefficient optimization")
        candidates.append((result.fun, result.x))
    loss, solution = min(candidates, key=lambda u: u[0])
    return (
        bias + mapping @ solution,
        loss,
        len(candidates),
        sum(s <= loss + 1e-8 for s, _ in candidates),
    )


def calibrate(root, folder):
    out = folder / "fit"
    d.guard(root, out)
    x, a, w, profile = pilots(folder)
    cases = exports.cohort("pilot")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    folds = []
    for power in (None, *POWERS):
        keep = np.array([case.power != power for case in cases])
        require(keep.sum() == (8 if power is None else 6), "Incorrect power fold")
        result = []
        for name in NAMES:
            d.guard(root, out)
            if name in FIXED:
                coefficients = np.array(FIXED[name], dtype=float)
                loss = (
                    objective(
                        x[keep].reshape(-1, 4), a[keep].reshape(-1, 5), w[keep].sum(), coefficients
                    )[0]
                    / keep.sum()
                )
                count = matched = 0
            else:
                coefficients, loss, count, matched = estimate(x[keep], a[keep], w[keep], name)
            held = keep if power is None else ~keep
            check = (
                objective(
                    x[held].reshape(-1, 4), a[held].reshape(-1, 5), w[held].sum(), coefficients
                )[0]
                / held.sum()
            )
            result.append(np.r_[coefficients, loss, check, count, matched])
            if power is None:
                print(name, np.round(coefficients, 5), round(loss, 6), matched, count, flush=True)
        folds.append(result)
        print("omitted", power, "complete", flush=True)
    d.guard(root, out)
    hashes = {"fits.npz": hd.persist(out, "fits.npz", results=np.array(folds), profile=profile)}
    hd.save(
        out,
        "pilot",
        "cpu",
        hashes,
        names=NAMES,
        powers=POWERS,
        pilot=exports.digest(folder / "pilot/done.json"),
    )


def fitted(folder):
    dest = folder / "fit"
    meta = json.loads((dest / "done.json").read_bytes())
    require(
        meta["group"] == "pilot"
        and meta["checkpoint"] == c8.CHECKPOINT
        and tuple(meta["names"]) == NAMES
        and tuple(meta["powers"]) == POWERS
        and meta["pilot"] == exports.digest(folder / "pilot/done.json")
        and meta["files"]["fits.npz"] == exports.digest(dest / "fits.npz"),
        "Wrong fit",
    )
    with np.load(dest / "fits.npz", allow_pickle=False) as rec:
        table = rec["results"]
        profile = rec["profile"]
    require(
        table.shape == (5, len(NAMES), 8) and np.isfinite(table).all(), "Incomplete coefficients"
    )
    return dict(zip(NAMES, table[0, :, :4], strict=True)), profile, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder"):
        parser.add_argument(name, type=Path)
    calibrate(**vars(parser.parse_args()))
