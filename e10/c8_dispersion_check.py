"""Direct trigonometric reference for the E10-C8-T closed density test."""

import argparse
from pathlib import Path

import numpy as np
from freerun import fidelity, inputs
from scipy.special import iv

from e0.physics import EV, MASS

from . import c8_dispersion as t
from . import c8_dispersion_report as report
from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_scan_inputs as src
from .c8 import require


def grad(a):
    z = np.empty_like(a)
    z[1:-1] = (a[2:] - a[:-2]) * 0.5
    z[0] = a[1] - a[0]
    z[-1] = a[-1] - a[-2]
    return z


def reference(frame, geo):
    dx = (geo["x"][-1] - geo["x"][0]) / 36
    length = geo["y"][-1] - geo["y"][0]
    f = geo["b_i"][2] / geo["jacobgeo"] / geo["bmag"] * 2e-6 * 12 / length / dx
    ne, ni = frame[:2].astype(float).sum(axis=2)
    me, mi = MASS["elc"], MASS["ion"]
    pe, pi = frame[6:8].astype(float).sum(axis=2) * np.array([me, mi])[:, None, None] / 2
    te, ti = pe / ne, pi / ni
    v = (f * grad(frame[8].astype(float))).mean(axis=1)
    fac = -f.mean(axis=1) / EV
    s = fac * grad(pe) / ne
    n = fac * te * grad(ne) / ne
    m = fac[:12] * te[:12] * grad(ti)[:12] / ti[:12]
    v, n, s = v[:12], n[:12], s[:12]
    speeds = []
    for k in range(1, 6):
        factor = (2 * np.pi * k / (length * EV)) ** 2
        w = geo["gij"][3, :12] * factor
        rho = ((w / geo["bmag"][:12] ** 2).mean(axis=1)) * mi
        cold = rho * te[:12]
        b0 = w.mean(1) * te[:12] * (mi + me) * 2e19 / 1.129**2 / (ne[:12] / 24)
        b = rho * ti[:12]
        g, g1 = (iv(i, b) * np.exp(-b) for i in (0, 1))
        den = ti[:12] + te[:12] * (1 - g)
        flr = n * g * ti[:12] / den
        ions = flr + m * b * (g1 - g) * ti[:12] / den
        r = np.stack(
            (
                v * 0,
                v,
                v + s / 2,
                v + s,
                v + n,
                v + s - n,
                v + n / (1 + cold),
                v + n / (1 + b0),
                v + flr,
                v + ions,
            )
        )
        speeds.append(sum(r[:, i::2, j::2] for i in range(2) for j in range(2)) / 4)
    return np.stack(speeds, -1)


def direct(frame, next_frame, speeds):
    ys = np.outer(np.arange(24), np.arange(1, 6)) * 2 * np.pi / 24
    matrix = np.cos(ys) - 1j * np.sin(ys)
    waves = []
    for state in (frame, next_frame):
        values = state[:2, :12].astype(float).sum(0) / 2e19
        x = sum(values[i::2, :, j::2] for i in range(2) for j in range(2)) / 4
        waves.append((x.swapaxes(1, 2) @ matrix) / np.sqrt(6))
    before, after = waves
    angle = np.angle(after) - np.angle(before) + speeds * np.arange(1, 6) * np.pi / 6
    return (abs(after) * abs(before) * (1 - np.cos(angle))).sum(axis=(1, 2))


def run(root, folder, out):
    receipts = root / "h1/receipts"
    cases = hd.cases("heads")
    markers = inputs.prepare(receipts).validation
    proofs = fidelity.tails(root / "fig11", cases)
    delta, errors = [], []
    for (case, row), marker, expected in zip(
        t.records(folder, "heads"), markers, cases, strict=True
    ):
        src.guard(root, folder)
        require(case == expected, "Unexpected validation case")
        item = fidelity.window(receipts, root / "fig11", case, marker, proofs[case.sid])
        score, _, steps = report.measure(row, "closed")
        with np.load(receipts / case.prefix / "core/geometry.npz") as g:
            geo = {k: g[k].astype(float) for k in ("b_i", "bmag", "jacobgeo", "x", "y", "gij")}
        loss = []
        for i, p in enumerate(ph.POSITIONS):
            v = reference(item.fields[p], geo)
            delta.append(np.max(abs(v - steps[i])))
            loss.append(direct(item.fields[p], item.fields[p + 1], v))
        errors.extend(abs(np.sum(loss, 0) / score[0] - 1).ravel())
    require(max(delta) < 1e-10 and max(errors) < 1e-10, "T check failed")
    src.write_json(
        out,
        "verification.json",
        {
            "profiles": len(delta),
            "losses": len(errors),
            "max_abs_patch_error": float(max(delta)),
            "max_relative_loss_error": float(max(errors)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
