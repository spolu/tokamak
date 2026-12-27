"""E10-C8-D: signed binormal pressure profiles and matched sampling controls."""

import argparse
import os
import time
from functools import cache
from pathlib import Path

import numpy as np
import torch
from forecast import exports

from e0.physics import CHARGE, MASS

from . import c8_heads as hd
from . import c8_phase as ph
from . import c8_stencil as st
from . import probe
from .c8 import require

SOURCE = {
    "pilot": "71261b8c0dafe87d36071233554649531371fa1a6f8d1965985e56424c370628",
    "heads": "6c059bf0126301a0f2ba1dd7aa7f40bc4569ded0d7208327186169d43550b02b",
    "edits": "d3fdb64f71cfda7899ffd9fe3f214b3b5af12db248c64d711e81c850dd8a6379",
}
SPECIES = ("elc", "ion")
SIGNALS = ("pair", "density", "potential")


def guard(root, out):
    ph.guard(root, out)
    for p in (root / "inspect-c8/phase", exports.SPLIT.parent / "results/E10/c8/diamagnetic"):
        require(not any(os.path.lexists(p / k) for k in ("HOLD", "STOP")), "Stopped")


def previous(folder, group):
    src = folder.parent / "phase" / group
    require(exports.digest(src / "done.json") == SOURCE[group], "Changed phase evidence")
    return hd.records(src, "heads" if group == "edits" else group, ph.positions(group))


@cache
def fourth(n):
    """Differentiate degree-four interpolation, shifting the stencil at either end."""
    require(n >= 5, "Short grid")
    m = np.zeros((n, n))
    for i in range(n):
        start = max(0, min(i - 2, n - 5))
        indexes = np.arange(start, start + 5)
        design = (indexes - i)[None, :] ** np.arange(5)[:, None]
        m[i, indexes] = np.linalg.solve(design, [0, 1, 0, 0, 0])
    return m


def derivative(a, dx, order):
    if order == "fourth":
        return np.einsum("ij,j...->i...", fourth(len(a)), a) / dx
    require(order in ("native", "coarse"), "Unknown stencil")
    return np.gradient(a, dx, axis=0)


def coarse(x, axis):
    require(x.shape[axis] % 2 == 0, "Odd grid length")
    return 0.5 * (
        np.take(x, np.arange(0, x.shape[axis], 2), axis=axis)
        + np.take(x, np.arange(1, x.shape[axis], 2), axis=axis)
    )


def profiles(frame, grid, order="native"):
    """Return three displacements in y patches (not cells) in the order E, electron, ion."""

    def radial(x):
        return coarse(x, 0) if order == "coarse" else x

    dx = grid.dx * (2 if order == "coarse" else 1)
    pref = radial(grid.factor) * probe.DT / (2 * grid.dy)
    phi = radial(frame[8].astype(float))
    e = (pref * derivative(phi, dx, order)).mean(1)
    result = [e]
    for s, species in enumerate(SPECIES):
        n = radial(frame[s].astype(float).mean(1))
        pressure = 0.5 * MASS[species] * radial(frame[6 + s].astype(float).mean(1))
        require(
            (n > 0).all() and np.isfinite(pressure).all(),
            "Invalid binormal mean density or pressure",
        )
        result.append(pref.mean(1) * derivative(pressure, dx, order) / (CHARGE[species] * n))
    d = coarse(np.stack(result), -1)
    if order != "coarse":
        d = coarse(d, 1)
    require(d.shape == (3, 18, 8) and np.isfinite(d).all(), "Invalid drift profile")
    return d, e


def shift(z, displacement):
    """Positive displacement moves structure to increasing y. Units are samples on this grid."""
    n = z.shape[-2]
    angle = -2 * np.pi * displacement[..., None, :] * np.fft.fftfreq(n)[:, None]
    factor = np.exp(1j * angle)
    factor[..., n // 2, :] = np.cos(angle[..., n // 2, :])
    return np.fft.ifft(np.fft.fft(z, axis=-2) * factor, axis=-2)


def native_density(frame):
    return frame[:2].astype(float).mean(0) / 1e19


def density24(n):
    return ph.analytic(coarse(coarse(n, 0), -1))


def null(n, e, steps):
    # Translate the *real* native signals before averaging or taking the analytic signal.
    translated = shift(n, 2 * steps * e)
    require(
        np.max(np.abs(translated.imag)) < 1e-10 * max(1, np.max(abs(n))), "Invalid real translation"
    )
    return ph.analytic(ph.average(translated.real)), density24(translated.real)


def sample(item, p, grid, r):
    frames = item.fields[-200:]
    x = frames[p]
    d, e = profiles(x, grid)
    np.testing.assert_allclose(d[0], r["velocity"][1].mean(1), rtol=1e-11, atol=1e-12)
    n = native_density(x)
    np.testing.assert_allclose(ph.analytic(ph.average(n)), r["now"][2], atol=1e-12)
    np.testing.assert_allclose(ph.analytic(ph.average(x[8].astype(float))), r["now"][3], atol=1e-12)
    return (
        {
            "d": d,
            "n_min": np.min(x[:2].astype(float).mean(2)),
            "bad_n": np.sum(x[:2] <= 0),
            "bad_pressure": np.sum(x[6:8] <= 0),
            "bad_pressure_mean": np.sum(x[6:8].astype(float).mean(2) <= 0),
            "now": r["now"][[0, 2, 3]],
            "label": r["label"][[0, 2, 3]],
        },
        n,
        e,
    )


@torch.inference_mode()
def collect(root, weights, folder, group, device):
    out = folder / group

    def check():
        guard(root, out)

    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    axes = ph.Axes.load(model, folder.parent / "values/pilot")
    runs = (
        st.pilots(root, scales, check)
        if group == "pilot"
        else (x for x, _, _ in hd.histories(root, group, scales, markers, files, check))
    )
    records = iter(previous(folder, group))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = {}
    for item in runs:
        grid, _ = ph.geometry(root, item)
        static = ph.conditioning(item, scales, device)
        for p in ph.positions(group):
            check()
            case, pos, r = next(records)
            require(case == item.case and p == pos, "Different phase origin")
            row, n, e = sample(item, p, grid, r)
            if group == "heads":
                frame = item.fields
                require(len(frame) == 200, "Expected verified validation tail")
                # No label or later velocity enters any predictor.
                row.update(
                    fourth=profiles(frame[p], grid, "fourth")[0],
                    coarse=profiles(frame[p], grid, "coarse")[0],
                    stale=profiles(frame[p - 4], grid)[0],
                    n24=density24(n),
                )
                for steps in (1, 2):
                    small, large = null(n, e, steps)
                    row["null12_" + str(steps)] = small
                    row["null24_" + str(steps)] = large
                    row["density24_" + str(steps)] = density24(native_density(frame[p + steps]))
                row["later"] = ph.signal(model, axes, frame, p + 2, scales, static)[[0, 2, 3]]
            name = f"{case.sid}-{p}.npz"
            manifest[name] = hd.persist(out, name, **row)
        print(item.case.sid, group, round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        group,
        device,
        manifest,
        phase=SOURCE[group],
        axes=ph.PILOT,
        positions=ph.positions(group),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--group", choices=("pilot", "heads"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    collect(**vars(parser.parse_args()))
