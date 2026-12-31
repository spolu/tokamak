"""Diagnose radial structure in the fluctuating-velocity times zonal-density term only.

Pure snapshot arithmetic: no temperature, dynamics, extrapolated-primitive
division or feedback. Retain the native negative traces in this diagnostic.
"""

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.spatial import cases, panel, run, score

CS = 68962.91576470884
BASIS = ("mean", "x", "y", "z", "xy", "xz", "yz", "xyz")


def electric(g, phi):
    # x,y,z,node arrays; phi in units of 100 V.
    step = (start.STEP[0], start.STEP[1] * 24 / phi.shape[1], start.STEP[2])
    r = np.arange(8)
    d = np.stack(
        [
            (phi[..., r | bit] - phi[..., r & ~bit]) * np.sqrt(3) / dx
            for bit, dx in zip((1, 2, 4), step, strict=True)
        ]
    )
    a = np.cross(g[3:6, :, None, :, None], d, axis=0)
    return a - a.mean(axis=2, keepdims=True)


def faces(f, bit):
    left = np.where((np.arange(8) & bit) == 0)[0]
    right = left + bit
    a, b = f[..., left].mean(-1), f[..., right].mean(-1)
    midpoint = 0.5 * (a + b)
    change = np.sqrt(3) / 2 * (b - a)
    return midpoint - change, midpoint + change


def divergence(g, flux):
    dx, dy, dz = start.STEP
    ny = flux.shape[2]
    dy *= 24 / ny
    # Outward E×B flux zero at radial and sheath boundaries. Parallel
    # connection over x<12 uses conservative fractional cell translation.
    left, right = faces(flux[0], 1)
    fx = 0.5 * (left[1:] + right[:-1])
    radial = np.zeros_like(left)
    radial[:-1] -= fx / dx
    radial[1:] += fx / dx
    left, right = faces(flux[1], 2)
    fy = 0.5 * (np.roll(left, -1, axis=1) + right)
    transverse = (np.roll(fy, 1, axis=1) - fy) / dy
    left, right = faces(flux[2], 4)
    fz = 0.5 * (left[..., 1:] + right[..., :-1])
    parallel = np.zeros_like(left)
    parallel[..., :-1] -= fz / dz
    parallel[..., 1:] += fz / dz
    for x in range(12):
        r = 0.23018279736 + (x + 0.5) * dx - 0.04
        cells = 1.5 * (1.2 + 1.4 * (r / 0.23018279736) ** 2) * ny
        shift = int(np.floor(cells))
        frac = cells - shift
        for delta, w in ((shift, 1 - frac), (shift + 1, frac)):
            a = 0.5 * (right[x, :, -1] + np.roll(left[x, :, 0], delta)) * w / dz
            parallel[x, :, -1] -= a
            parallel[x, :, 0] += np.roll(a, -delta)
    return np.stack((radial, transverse, parallel)) / g[0, :, None, :]


def rates(g, velocity, background, ne, k):
    src = divergence(g, velocity * background[:, None, :, :])
    # Projection on the complex mode. Sum by axis at each x,z; retain the
    # contribution from the innermost two radial cells with the same divisor.
    a = score.mode(ne, k)
    b = np.fft.rfft(src, axis=2, norm="forward")[:, :, k]
    local = CS * 1e-6 * (a.conj() * b).real / np.vdot(a, a).real
    return dict(
        zip(
            ("x", "y", "z", "total", "inner"),
            [*local.sum(axis=(1, 2)), local.sum(), local[:, :2].sum()],
            strict=True,
        )
    )


def potential(g, dg, exe):
    shape = score.shape(dg.shape[2])
    q = (dg[1] - dg[0]) @ cases._basis()
    wire = g.transpose(1, 2, 0).astype("<f8").tobytes() + q.swapaxes(1, 2).astype("<f8").tobytes()
    out = subprocess.check_output([exe], input=wire, timeout=10)
    phi = np.frombuffer(out, "<f8").reshape(shape).swapaxes(1, 2)
    np.testing.assert_allclose(
        phi.mean(-1), score.parallel.projected(g, dg[1] - dg[0], "all8"), rtol=2.0e-10, atol=2.0e-11
    )
    return phi


def calculate(root, binaries, check, out):
    inputs.guard(root, out, binaries, check, Path(__file__).parent)
    record = []
    with (check / "tendency.csv").open() as f:
        lookup = {
            (r["run"], int(r["ny"]), int(r["frame"]), int(r["k"]), r["arm"]): float(
                r["perturbed_flow"]
            )
            for r in csv.DictReader(f)
        }
    for sid, ny in run.GRIDS:
        g, frames = cases.load(root, sid, ny)
        for tag in run.frames(sid, ny)[1:]:
            inputs.guard(root, out)
            _, a = frames[tag]
            alt = panel.contrast(a)
            ne = a[0, ..., 0]
            before = a[0].mean(axis=1)
            after = alt[0].mean(axis=1)
            removed = before - after
            B = cases._basis()
            computed = potential(g, a, binaries / f"check_poisson{ny}")
            for field, phi in (("solve", computed), ("diagnostic", a[8] @ B)):
                velocity = electric(g, phi)
                for k in score.targets(sid, ny, tag):
                    key = {"run": sid, "ny": ny, "frame": tag, "k": k, "field": field}
                    parts = {
                        name: rates(g, velocity, u @ B, ne, k)
                        for name, u in (("native", before), ("contrast", after))
                    }
                    for i, label in enumerate(BASIS[1:], 1):
                        parts[label] = rates(g, velocity, removed[..., i, None] * B[i], ne, k)
                    for axis in parts["native"]:
                        np.testing.assert_allclose(
                            parts["native"][axis] - parts["contrast"][axis],
                            sum(parts[q][axis] for q in BASIS[1:]),
                            rtol=2.0e-10,
                            atol=2.0e-10,
                        )
                    if field == "solve":
                        for arm in ("native", "contrast"):
                            if run.reject(sid, arm):
                                continue
                            value = lookup.pop((sid, ny, tag, k, arm))
                            np.testing.assert_allclose(
                                parts[arm]["total"], value, atol=2.0e-7, rtol=2.0e-7
                            )
                    record.extend(key | {"background": term, **r} for term, r in parts.items())
    if lookup:
        raise ValueError("unscored rate")
    response.output(out, {"drive": record})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "bin", "check", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    calculate(args.root, args.bin, args.check, args.out)
