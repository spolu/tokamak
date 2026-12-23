"""E9 reductions from authenticated late windows; no remote reads or test admission."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.data import GRID
from forecast.exports import cohort, digest
from freerun import inputs, radial, setup

from e0 import floor, moment9
from e0.physics import EV
from e10.transport import WINDOW, cases

SITE = 12
CELLS = np.arange(1, 35)
CENTER = SITE - 1
STEPS = (5, 10, 25)
TARGETS = ("turbulent", "signed", "heat")
ORIGINS = np.arange(49, WINDOW - max(STEPS))
PAST = 4
PROFILES = ("ne", "ni", "Te", "Ti")
AMPLITUDES = ("ne_rms", "ni_rms", "Te_rms", "Ti_rms", "phi_rms", "v_rms")
DIRECTIONAL = ("Tpare", "Tperpe", "Tpari", "Tperpi")
SHEAR = ("vy", "shear_y", "shear_i", "shear_e")
LABELS = (*PROFILES, *AMPLITUDES, *DIRECTIONAL, "turbulent")
TRAIN = len(cohort("pilot"))
ROSTER = (*cohort("pilot"), *cohort("validation"))


def guard(root, out):
    for path in (
        root,
        out,
        root.parent,
        out.parent,
        Path("."),
        Path("e1"),
        Path("e1/.private"),
        Path(".e0"),
        Path("e9"),
        Path("results/E9"),
    ):
        if (path / "HOLD").exists():
            raise RuntimeError("Hold")


def cut(fields, geo):
    p = radial.midplane(fields, geo, CELLS)
    d = moment9.diagnostics(p.fields, p.exb, p.grad_b)
    return p, d


def mean(x, weight):
    return np.sum(x * weight, axis=-1)


def targets(n, v, gamma, temp, w, start, steps):
    """One joint covariance over y and time per block. start is the first included row."""
    index = np.asarray(start)[:, None] + np.arange(steps)
    if np.min(index) < 0 or np.max(index) >= len(n):
        raise ValueError("Bad support")

    def avg(a):
        return mean(a, w).mean(1)

    def cov(a, b):
        l, r = a[index], b[index]
        return avg((l - avg(l)[:, None, None]) * (r - avg(r)[:, None, None]))

    return np.column_stack(
        (cov(n, v) / 1e20, avg(gamma[index]) / 1e20, 1.5 * EV * cov(temp, gamma) / 1e3)
    )


def radial_correlation(x, w):
    """Pearson overlap with the central ring after subtracting each snapshot's y mean."""
    fluct = x - mean(x, w)[..., None]
    local = fluct[:, CENTER : CENTER + 1]
    cross = np.sum(fluct * local * w, axis=(0, 2))
    norm = np.sum(fluct**2 * w, axis=(0, 2))
    return cross / np.sqrt(norm * norm[CENTER])


def reach(r):
    """Interpolate the first half-height inward and outward; return distances in cells."""
    return [floor.crossing(side, 1.0) for side in (r[CENTER::-1], r[CENTER:])]


def extract(fields, geo):
    if fields.shape != (WINDOW, 9, *GRID):
        raise ValueError("Incomplete late window")
    p, d = cut(fields, geo)
    w = p.weight
    n = d["ni"]
    v = p.exb
    values = {k: mean(d[k], w) for k in (*PROFILES, *DIRECTIONAL)}
    for key in (*PROFILES, "phi", "v"):
        x = v if key == "v" else d[key]
        values[key + "_rms"] = np.sqrt(mean((x - mean(x, w)[..., None]) ** 2, w))
    values["turbulent"] = (
        mean((n - values["ni"][..., None]) * (v - mean(v, w)[..., None]), w) / 1e20
    )
    rings = np.stack([values[k] for k in LABELS], axis=-1)
    # Binormal E×B velocity from the same potential, then radial shear. Largest stencil: ±2.
    x, z = geo["x"], geo["z"]
    dx = float(x[1] - x[0])
    if not np.allclose(np.diff(x), dx):
        raise ValueError("Nonuniform radial grid")
    phi = fields[:, 8].astype(float)
    dx_phi = (phi[:, 2:, :, 8] - phi[:, :-2, :, 8]) / (2 * dx)
    dz_phi = (phi[:, 1:-1, :, 9] - phi[:, 1:-1, :, 7]) / (z[9] - z[7])
    bx, _, bz = geo["b_i"][:, 1:-1, :, 8].astype(float)
    denom = geo["jacobgeo"][1:-1, :, 8].astype(float) * geo["bmag"][1:-1, :, 8]
    vy = mean((bz * dx_phi - bx * dz_phi) / denom, w)
    shear = [vy[:, CENTER]]
    for speed in (vy, mean(d["ui"], w), mean(d["ue"], w)):
        shear.append((speed[:, CENTER + 1] - speed[:, CENTER - 1]) / (2 * dx))
    local = np.stack(shear, axis=-1)
    signals = [q[:, CENTER] for q in (n, v, d["Gammai"], d["Ti"])]
    y = np.stack([targets(*signals, w[CENTER], ORIGINS + 1, h) for h in STEPS], axis=1)
    past = np.stack(
        [targets(*signals, w[CENTER], ORIGINS - h + 1, h) for h in (*STEPS, 50)], axis=1
    )
    checks = {}
    for k in ("turbulent", "ni", "Ti"):
        series = values[k][:, CENTER]
        flags = floor.block_check(series)
        checks[k] = {
            "tau_us": 2 * flags["tau_frames"],
            "drift": flags["drift_flag"],
            "under_sampled": flags["under_sampled"],
            "half_change": float(series[100:].mean() / series[:100].mean() - 1),
        }
    for k, arr in (("density", n), ("velocity", v)):
        r = radial_correlation(arr, w)
        checks[k] = {"correlation": r.tolist(), "half_cells": reach(r)}
    checks["dx_mm"] = 1000 * dx
    checks["nonpositive"] = moment9.nonpositive(p.fields).sum(axis=(0, 2, 3)).tolist()
    return {"rings": rings, "shear": local, "target": y, "past": past}, checks


def verify_reference(path, fields, output):
    """Independent E0 cuts, stored drift and explicit pairwise covariance."""
    with np.load(path, allow_pickle=False) as ref:
        if tuple(ref["ix"]) != (5, SITE, 26) or int(ref["iz"]) != 8:
            raise ValueError("Wrong E0 reference")
        np.testing.assert_array_equal(fields[..., SITE, :, 8], ref["moment9"][:, :, 1])
        w = ref["weight"][1]
        ni, v = ref["moment9"][:, 1, 1].astype(float), ref["exb_x"][:, 1].astype(float)
        diag = moment9.diagnostics(ref["moment9"], ref["exb_x"], ref["grad_b_x"])
        mat = np.stack([ni, v, diag["Gammai"][:, 1], diag["Ti"][:, 1]], axis=0)
        for start, key in [(1, "target"), (0, "past")]:
            for i, h in enumerate(STEPS if start else (*STEPS, 50)):
                rows = []
                for t in ORIGINS:
                    j = t + 1 if start else t + 1 - h
                    arr = mat[:, j : j + h].reshape(4, -1)
                    weights = np.tile(w, h)
                    cv = np.cov(arr, aweights=weights, ddof=0)
                    rows.append(
                        (
                            cv[0, 1] / 1e20,
                            np.average(arr[2], weights=weights) / 1e20,
                            1.5 * EV * cv[2, 3] / 1e3,
                        )
                    )
                np.testing.assert_allclose(rows, output[key][:, i], rtol=2e-8, atol=1e-8)


def train_span(x, count):
    """Orthogonal coordinates in the training-frame span. No test-dependent PCA or truncation."""
    ref = x[:count]
    # Stream cross-products. The dual matrix is just count × count.
    cross = np.concatenate([block @ ref.T for block in np.array_split(x, 12)]).astype(float)
    gram = (cross[:count] + cross[:count].T) / 2
    eigen, axes = np.linalg.eigh(gram)
    if eigen[0] <= 0:
        raise ValueError("Training frame basis lacks rank")
    reduced = (cross @ axes) / np.sqrt(eigen)
    scale = np.linalg.norm(gram)
    residual = float(np.linalg.norm(reduced @ reduced[:count].T - cross) / scale)
    if residual > 2e-4:
        raise ValueError("Inaccurate frame inner products")
    return reduced, {
        "rank": count,
        "gram_error": residual,
        "condition": float(eigen[-1] / eigen[0]),
    }


def prepare(root, out):
    guard(root, out)
    setup.frozen()
    panel = inputs.prepare(root / "h1/receipts")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows, checks = [], {}
    length = int(ORIGINS[-1]) + 1
    frames = np.empty((len(ROSTER), length, 9, *GRID), dtype=np.float32)
    for group in ("pilot", "validation"):
        for run, geo in cases(root, panel, group):
            guard(root, out)
            if run.case != ROSTER[len(rows)]:
                raise ValueError("Changed roster")
            fields = run.fields[-WINDOW:]
            frames[len(rows)] = fields[:length]
            row, checks[run.case.sid] = extract(fields, geo)
            verify_reference(root / "h1/receipts" / run.case.prefix / "reference.npz", fields, row)
            rows.append(row)
            print("verified", group, len(rows), flush=True)
    # One physical standard deviation per channel, fitted on real pilot inputs only.
    for channel in range(9):
        train = frames[:TRAIN, :, channel]
        mu, std = train.mean(dtype=float), train.std(dtype=float)
        if not 0 < std < np.inf:
            raise ValueError("Invalid scale")
        frames[:, :, channel] -= mu
        frames[:, :, channel] /= std
    full, stats = train_span(frames.reshape(len(ROSTER) * length, -1), TRAIN * length)
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    arrays["full"] = full.reshape(len(rows), length, -1)
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Invalid panel")
    with (out / "panel.npz").open("xb") as f:
        np.savez(f, **arrays)
    receipt = {"panel": digest(out / "panel.npz"), "cases": checks, "full": stats}
    with (out / "verified.json").open("x") as f:
        json.dump(receipt, f, allow_nan=False)
        f.write("\n")


def load(out):
    receipt = json.loads((out / "verified.json").read_bytes())
    if (
        list(receipt["cases"]) != [r.sid for r in ROSTER]
        or digest(out / "panel.npz") != receipt["panel"]
    ):
        raise ValueError("Changed data")
    with np.load(out / "panel.npz", allow_pickle=False) as src:
        return dict(src), receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    prepare(**vars(cli.parse_args()))
