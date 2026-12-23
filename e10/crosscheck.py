"""Independent moment and drift cross-check on E0's authenticated separatrix cuts."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast.exports import cohort
from freerun import inputs, setup

from e0.physics import EV, MASS

from .check_law import C


def quantities(z):
    """Use stored E0 drift stencils and a separate weighted reduction, not FAFT forecasts."""
    if list(z["ix"]) != [5, 12, 26] or int(z["iz"]) != 8:
        raise ValueError("Wrong sites")
    x = z["moment9"][:, :, 1].astype(float)
    n = x[:, 1]
    if np.any(n <= 0):
        raise ValueError("Invalid ion density at the separatrix")
    a = MASS["ion"] / EV * (x[:, 5] / n - (x[:, 3] / n) ** 2)
    b = MASS["ion"] / (2 * EV) * x[:, 7] / n
    v = z["exb_x"][:, 1].astype(float)
    gamma = n * (v + b * z["grad_b_x"][1])
    weights = np.tile(z["weight"][1], 10)
    if not np.isfinite([a, b, gamma, v]).all():
        raise ValueError("Invalid physical cut")
    rows = []
    for i in range(0, 200, 10):
        block = slice(i, i + 10)
        cov = np.cov([r[block].ravel() for r in (n, v, a, b, gamma)], aweights=weights, ddof=0)
        gap = np.average((b - a)[block].ravel(), weights=weights)
        par = EV / 2000 * cov[2, 4]
        perp = EV / 1000 * cov[3, 4]
        rows.append((par, perp, (2 * par - perp) / 3, par + perp, EV / 1000 * cov[0, 1] * gap))
    return np.array(rows)


def check(rows, law=None):
    par, perp, p, q, x = rows.transpose(2, 0, 1)
    if law is not None:
        for k, item in zip(("par", "perp", "P", "Q", "X"), (par, perp, p, q, x), strict=True):
            np.testing.assert_allclose(item.mean(1), law["mean_by_run"][k], rtol=2e-8, atol=1e-8)
    result = {
        "runs": len(p),
        "blocks": int(p.size),
        "opposed": int(((par > 0) & (perp < 0)).sum()),
        "slope_by_run": ((p * x).sum(1) / (x**2).sum(1)).tolist(),
    }
    for i, t in enumerate(("now", "ahead")):
        target = p[:, i:]
        error = abs(target - C * x[:, : 20 - i]).mean(1)
        if law is not None:
            np.testing.assert_allclose(
                error, law[t]["P"]["wave"]["mae_by_run"], rtol=2e-8, atol=1e-8
            )
        result[t] = float(np.mean(error / abs(target).mean(1)))
    return result


def main(root, law, out):
    setup.frozen()
    base = root / "h1/receipts"
    inputs.prepare(base)  # Verifies reference payloads and the full marker roster.
    raw = json.loads(law.read_bytes())
    report = {}
    for group in ("pilot", "validation", "remaining_train"):
        more = group == "remaining_train"
        runs = [r for r in cohort("train32") if r not in cohort("pilot")] if more else cohort(group)
        rows = []
        for run in runs:
            with np.load(base / run.prefix / "reference.npz", allow_pickle=False) as z:
                rows.append(quantities(z))
        report[group] = check(np.stack(rows), None if more else raw[group]["sites"]["12"])
        report[group]["order"] = [r.sid for r in runs]
    with out.open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("law", type=Path)
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
