"""Independent E0 cuts, time splits and a post-hoc check on the saved XL warm trajectories."""

import argparse
from pathlib import Path

import numpy as np
from freerun import fidelity, inputs, radial, setup

from e9.dataset import ROSTER, SITE, TRAIN
from e9.faft import saved
from e9.score import write

from .alignment import CASES, GROUPS, check, restore, spectrum
from .transport import cases


def repeated(n, v, w):
    """Independent weighted pairs and a direct DFT, not the spectral extraction path."""
    covariances = np.stack([np.cov(a, b, aweights=w, ddof=0) for a, b in zip(n, v, strict=True)])
    h = np.sqrt(covariances[:, 0, 0] * covariances[:, 1, 1]) / 1e20
    g = covariances[:, 0, 1] / 1e20
    r = g / h

    def coefficients(a):
        y = np.arange(24)
        z = a - np.average(a, weights=w, axis=1)[:, None]
        mat = np.exp(-2j * np.pi * y[:, None] * np.arange(1, 12) / 24)
        return (z * np.sqrt(w)) @ mat / np.sqrt(24)

    x, y = map(coefficients, (n, v))
    prod = 2 * x.conj() * y / 1e20
    low = prod[:, :2].real.sum(1)
    mag = abs(prod[:, :2]).sum(1)
    if np.any(mag <= 0):
        raise ValueError("Undefined low phase")
    return {
        "G": g,
        "rho": r,
        "H": h,
        "low_G": low,
        "rest_G": g - low,
        "low_rho": low / h,
        "low_size": mag,
        "low_cos": low / mag,
        "mid_G": prod[:, 2:5].real.sum(1),
        "k1": prod[:, 0].real,
        "k2": prod[:, 1].real,
    }


def summary(n, v, w, extra):
    truth = repeated(n, v, w)
    for key in ("G", "rho", "H"):
        np.testing.assert_allclose(truth[key], extra[key], atol=2e-10)
    np.testing.assert_allclose(truth["low_rho"], extra["c"][:, 0], atol=2e-12)
    rows = {}
    for label, sl in [
        ("full", slice(None)),
        ("first", slice(None, 100)),
        ("last", slice(100, None)),
    ]:
        if label != "full" and len(n) == 100:
            continue
        avg = {k: x[sl].mean() for k, x in truth.items()}
        joint = np.cov(n[sl].ravel(), v[sl].ravel(), aweights=np.tile(w, len(n[sl])), ddof=0)
        avg["joint_G"] = joint[0, 1] / 1e20
        avg["joint_rho"] = joint[0, 1] / np.sqrt(joint[0, 0] * joint[1, 1])
        avg["cov_low"] = avg["low_G"] - avg["low_size"] * avg["low_cos"]
        if "periodic_bands" in extra:
            avg["periodic_low"] = extra["periodic_bands"][sl, 0].mean()
            avg["phi_quadrature_low"] = extra["voltage_q"][sl, 0].mean()
        rows[label] = avg
    return rows


def pair_rows(values):
    pairs = []
    for c, positive in values.items():
        if c.delta < 0:
            continue
        (partner,) = [
            r for r in values if (r.kappa, r.delta, r.power) == (c.kappa, -c.delta, c.power)
        ]
        negative = values[partner]
        for period, a in positive.items():
            b = negative[period]
            diff = {name: a[name] - b[name] for name in a}
            diff["via_low_size"] = diff["low_size"] * (a["low_cos"] + b["low_cos"]) / 2
            diff["via_low_cos"] = diff["low_cos"] * (a["low_size"] + b["low_size"]) / 2
            np.testing.assert_allclose(
                diff["low_G"],
                diff["via_low_size"] + diff["via_low_cos"] + diff["cov_low"],
                atol=1e-12,
            )
            (group,) = [k for k, idx in GROUPS.items() if c in CASES[idx]]
            pairs.append(
                {
                    "panel": group,
                    "kappa": c.kappa,
                    "abs_delta": c.delta,
                    "MW": c.power,
                    "period": period,
                    "positive": c.sid,
                    "negative": partner.sid,
                    **diff,
                }
            )
    return pairs


def main(root, cache, dest):
    check(root, cache)
    setup.frozen()
    base = root / "h1/receipts"
    panel = inputs.prepare(base)
    d = restore(cache)
    verified = {}
    for i, case in enumerate(CASES):
        with np.load(base / case.prefix / "reference.npz", allow_pickle=False) as rec:
            n, v, w = (
                rec["moment9"][:, 1, 1].astype(float),
                rec["exb_x"][:, 1].astype(float),
                rec["weight"][1].astype(float),
            )
        verified[case] = summary(
            n, v, w, {k: d[k][i] for k in ("G", "H", "rho", "c", "periodic_bands", "voltage_q")}
        )
    files, _, _ = fidelity.evidence(root / "free2/w01")
    scale = panel.scales.fields
    predicted = {}
    for case, geo in cases(root, panel, "validation"):
        check(root, cache)
        z = saved(root, files, case)
        fields = z * scale.std[:, None, None, None] + scale.mean[:, None, None, None]
        plane = radial.midplane(fields, geo, [SITE])
        n, v, w, phi = (
            plane.fields[:, 1, 0],
            plane.exb[:, 0],
            plane.weight[0],
            plane.fields[:, 8, 0],
        )
        predicted[case.case] = summary(n, v, w, spectrum(n, v, phi, w))
    if len(predicted) != len(ROSTER) - TRAIN:
        raise ValueError("Missing warm runs")
    write(dest / "bands.csv", pair_rows(verified))
    write(dest / "warm-bands.csv", pair_rows(predicted))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "cache", "dest"):
        cli.add_argument(arg, type=Path)
    main(**vars(cli.parse_args()))
