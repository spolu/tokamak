"""Independent native-profile and circular-loss checks, plus descriptive radial aggregates."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import fidelity, inputs

from e0.physics import CHARGE, MASS

from . import c8_drift as d
from . import c8_drift_fit as fit
from . import c8_drift_score as score
from . import c8_head_report as prior
from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_phase_check as check
from . import c8_stencil_report as stencil
from .c8 import require

KEYS = ("stationary", "measured", "legacy", "pressure", "half")


def native(frame, grid):
    n = frame[:2].astype(float).sum(axis=2)
    pressure = np.stack(
        [
            frame[i + 6].astype(float).sum(1) * (MASS[k] / (2 * CHARGE[k]))
            for i, k in enumerate(("elc", "ion"))
        ]
    )
    # Use differences of signed pressure per charge, not the gradient of temperature.
    deriv = np.empty_like(n)
    deriv[:, 1:-1] = (pressure[:, 2:] - pressure[:, :-2]) / (2 * grid.dx)
    deriv[:, 0] = (pressure[:, 1] - pressure[:, 0]) / grid.dx
    deriv[:, -1] = (pressure[:, -1] - pressure[:, -2]) / grid.dx
    v = deriv / n * grid.factor.mean(1) * 1e-6 / grid.dy
    result = sum(v[:, i::2, j::2] for i in range(2) for j in range(2)) * 0.25
    electric = check.reference(frame[8], grid)[1].mean(1)
    return np.concatenate([electric[None], result])


def direct_error(z, label, dy):
    vec = np.zeros((2, 18, 12, 8))
    vec[1] = dy[:, None]
    y = check.direct(z, vec)
    return np.sum(abs(z) * abs(label) * (1 - np.cos(np.angle(y) - np.angle(label))), axis=(1, 2))


def run(root, folder, out):
    d.guard(root, folder)
    coeff, _, _ = fit.fitted(folder)
    pre = iter(fit.records(folder, "heads"))
    scored = iter(hd.records(folder / "scores", "heads", ph.POSITIONS))
    cases = exports.cohort("validation")
    receipts = root / "h1/receipts"
    markers = inputs.prepare(receipts).validation
    proofs = fidelity.tails(root / "fig11", cases)
    residual = []
    loss = []
    energy = []
    checks = []
    extent = []
    for case, marker in zip(cases, markers, strict=True):
        d.guard(root, folder)
        item = fidelity.window(receipts, root / "fig11", case, marker, proofs[case.sid])
        grid, _ = ph.geometry(root, item)
        pooled = 0
        products = 0
        for pos in ph.POSITIONS:
            ca, t, row = next(pre)
            cb, u, s = next(scored)
            require(case == ca == cb and pos == t == u, "Mismatched histories")
            drift = native(item.fields[pos], grid)
            np.testing.assert_allclose(drift, row["d"], atol=1e-10, rtol=1e-11)
            residual.append(np.max(abs(drift - row["d"])))
            electric, electron, ion = drift
            pressure = electric + coeff["pressure"][2] * electron + coeff["pressure"][3] * ion
            speeds = (electric * 0, electric, electric * 1.25, pressure, electric + 0.5 * electron)
            for i, key in enumerate(("label", "later")):
                observed = np.stack(
                    [direct_error(row["now"][0], row[key][0], (i + 1) * v) for v in speeds]
                )
                if i == 0:
                    pooled += observed
                for j, region in enumerate(ph.REGIONS.values()):
                    total = observed[:, region].sum(1)
                    ref = s["loss"][i, j, [score.RULES.index(k) for k in KEYS], 0, 0]
                    np.testing.assert_allclose(total, ref, rtol=1e-10)
                    checks.extend(abs(total / ref - 1))
            products += np.einsum("ixz,jxz->xij", drift, drift)
            extent.append(np.mean(drift, axis=-1))
        energy.append(products)
        loss.append(pooled)
    energy = np.stack(energy)
    loss = np.stack(loss)
    signed = np.stack(extent).reshape(16, -1, 3, 18).mean(1)
    rows = []
    for i in range(18):
        g = energy[:, i]
        cosine = g[:, 0, 1] / np.sqrt(g[:, 0, 0] * g[:, 1, 1])
        gain = 1 + 0.5 * g[:, 0, 1] / g[:, 0, 0]
        err = loss[:, :, i]
        rows.append(
            {
                "patch": i,
                "region": "closed" if i < 6 else "sol",
                **stencil.describe("cosine", cosine),
                "aligned": int((cosine > 0).sum()),
                **stencil.describe("projection", gain),
                **{k: np.median(signed[:, j, i]) for j, k in enumerate(("E", "electron", "ion"))},
                **{
                    k + "_skill": np.median(1 - err[:, j] / err[:, 0])
                    for j, k in enumerate(KEYS)
                    if j
                },
                **stencil.describe("half_vs_legacy", 1 - err[:, 4] / err[:, 2]),
                "half_wins": int((err[:, 4] < err[:, 2]).sum()),
            }
        )
    prior.dump(out, "radial", rows)
    with (out / "verification.json").open("x") as f:
        json.dump(
            {
                "max_displacement_difference": float(max(residual)),
                "phase_checks": len(checks),
                "max_relative_loss_difference": float(max(checks)),
            },
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
