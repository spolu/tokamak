"""E10-C8-I: differences of independent phase forecasts at a fixed site and signed mode."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import exports

from . import c8_dispersion as t
from . import c8_drift_fit as fit
from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_scan_inputs as src
from .c8 import require

RULES = ("E", "legacy", "half", "reverse", "ion", "N", "H", "half_N", "half_H", "split")
SETS = ("levels", "all", "E_match", "pressure", "disagree", "top20", "early", "late")
REFS = ("E", "ion", "half", "reverse")


def calibrate(folder):
    """Use exactly D's pilot objective on the neural pair, only the last two columns change."""
    rows = list(t.records(folder, "pilot"))
    require(tuple(c for c, _ in rows) == exports.cohort("pilot"), "Unexpected fit set")
    x, c, w, _ = fit.pilots(folder.parent / "diamagnetic")
    for i, (_, row) in enumerate(rows):
        u = row["cross"][:, 1].reshape(-1, 2, 5)
        z = (abs(u) - u.real).sum()
        np.testing.assert_allclose(c[i], u.sum(1) / z, atol=1e-14)
        np.testing.assert_allclose(w[i], abs(u).sum(1) / z, atol=1e-14)
        terms = np.moveaxis(row["split"], 1, -1).reshape(-1, 2)
        np.testing.assert_allclose(x[i, :, 2], terms.sum(1), atol=1e-12)
        x[i, :, 2:] = terms
    coeff, loss, count, matched = fit.estimate(x, c, w, "pressure")
    old, _, _ = fit.fitted(folder.parent / "diamagnetic")
    return {
        "N": float(coeff[2]),
        "H": float(coeff[3]),
        "ion": float(old["ion"][3]),
        "pilot_skill": float(1 - loss),
        "starts": count,
        "matched": matched,
        "source": exports.digest(folder / "pilot/done.json"),
    }


def predictors(row, coeff):
    e, s, ion = np.moveaxis(row["profiles"], 1, 0)
    n, h = np.moveaxis(row["split"], 1, 0)
    return np.stack(
        (
            e,
            1.25 * e,
            e + 0.5 * s,
            e - 0.5 * s,
            e + coeff["ion"] * ion,
            e + n,
            e + h,
            e + 0.5 * n,
            e + 0.5 * h,
            e + coeff["N"] * n + coeff["H"] * h,
        ),
        1,
    )


def selections(deltas, i, j):
    """All comparisons refer to forecasts with the same x,z and the same two origins."""
    e, _, half, _, ion = np.moveaxis(deltas[:, :5], 1, 0)
    match = abs(e) <= 0.05
    pressure = abs(half - e) >= 0.10
    gap = abs(half - ion)
    rank = np.argsort(-gap.ravel(), kind="stable")
    high = np.zeros(gap.size, bool)
    high[rank[: (gap.size + 4) // 5]] = True
    return np.stack(
        (
            np.ones_like(match),
            match,
            match & pressure,
            match & (gap >= 0.10),
            high.reshape(gap.shape),
            np.broadcast_to((j < 9)[:, None, None], match.shape),
            np.broadcast_to((i >= 9)[:, None, None], match.shape),
        )
    )


def contrast(c, i, j):
    """Preserve signs separately up to this point. Weight each by geometric mean of |C|."""
    z = c[j] * c[i].conj()
    mag = abs(z)
    return np.divide(z, np.sqrt(mag), out=np.zeros_like(z), where=mag != 0)


def evaluate(row, coeff, sl):
    v = predictors(row, coeff)[:, :, sl]
    c = row["cross"][:, :, sl]
    require(len(c) == 19 and c.shape[-2:] == (2, 5), "Unexpected observations")
    i, j = np.triu_indices(19, 1)
    delta = v[j] - v[i]
    groups = selections(delta, i, j)
    change = contrast(c, i, j)
    # Collapse the signed products only after taking temporal differences. Pool at
    # fixed mode for diagnostics. No large tensor of all field × rule phase errors.
    a = change.sum(-2)
    weight = abs(change).sum(-2)
    membership = groups.reshape(len(groups), -1).astype(float)

    def aggregate(z):
        return membership @ np.moveaxis(z, 1, 3).reshape(membership.shape[1], -1)

    normal = aggregate(weight).reshape(len(groups), len(t.LABELS), 5)
    losses = []
    for k in range(len(RULES)):
        f = np.exp(1j * delta[:, k, ..., None] * fit.WAVE)
        error = weight - (a * f[:, None]).real
        losses.append(aggregate(error).reshape(normal.shape))
    loss = np.stack(losses, 2)
    levels = t.mode_errors(c, v[..., None]).sum((0, 3, 4))
    size = membership.sum(1)
    support = np.r_[len(c) * v.shape[2] * 8, size].astype(int)
    require(np.all(loss >= -1e-10), "Negative loss")
    return {
        "loss": np.concatenate((levels[None], loss)),
        "support": support,
        "mass": np.concatenate((abs(c).sum((0, 2, 3, 4))[None], normal)),
        "zeros": int(np.count_nonzero(abs(change) == 0)),
    }


def run(root, folder, calibrate_only=False):
    out = folder / "identify"
    src.guard(root, out)
    if calibrate_only:
        out.mkdir(mode=0o700, exist_ok=False)
        coeff = calibrate(folder)
        src.write_json(out, "coefficients.json", coeff)
        print(coeff)
        return
    coeff = json.loads((out / "coefficients.json").read_bytes())
    require(coeff["source"] == exports.digest(folder / "pilot/done.json"), "Wrong fit inputs")
    manifest = {}
    for case, r in t.records(folder, "heads"):
        src.guard(root, out)
        group = [evaluate(r, coeff, sl) for sl in ph.REGIONS.values()]
        payload = {k: np.stack([g[k] for g in group]) for k in group[0]}
        name = f"{case.sid}.npz"
        manifest[name] = hd.persist(out, name, **payload)
        print(case.sid, "contrasts", flush=True)
    src.write_json(
        out,
        "done.json",
        {
            "files": manifest,
            "fit": exports.digest(out / "coefficients.json"),
            "source": exports.digest(folder / "heads/done.json"),
            "sets": SETS,
            "rules": RULES,
            "fields": t.LABELS,
            "regions": list(ph.REGIONS),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--calibrate-only", action="store_true")
    run(**vars(parser.parse_args()))
