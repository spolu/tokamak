"""Static swaps on baseline N only. No time evolution or boundary data from the future."""

import csv
import hashlib
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.drift import charge, operator, reduce, run
from gyrofluid.flux import budget, pair, score
from gyrofluid.flux.reduce import field as remap
from gyrofluid.geometric import chart, reference
from gyrofluid.inner import audit
from gyrofluid.limiter.panel import initial
from gyrofluid.node import waves
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require


def substitutions(n, k):
    """Change only the even or odd part on all tensor lines parallel to y."""
    change = k - n
    flipped = change[..., np.arange(8) ^ 2]
    return {
        "model": n,
        "even": n + (change + flipped) * 0.5,
        "odd": n + (change - flipped) * 0.5,
        "kinetic": k,
    }


def coefficients(state):
    """P1 1,y amplitudes averaged over the two x and two z nodes."""
    sign = np.where(np.arange(8) & 2, 1, -1)
    a = state - state[:, :, :1]
    values = np.stack([a.mean(-1), (a * sign).mean(-1)], axis=-1)
    return np.sqrt(2) * np.fft.rfft(values, axis=2, norm="forward")[:, :, 11]


def patterns(tag, model, native):
    a, b = coefficients(model), coefficients(native)
    for key, u, v in zip(
        ("x0", "x1", "c", "d"), [*a, *pair.split(a)], [*b, *pair.split(b)], strict=True
    ):
        row = tag | {"part": key}
        for name, data in [("fluid", u), ("kinetic", v)]:
            even, odd = data.T
            q = budget.project(even, odd)
            row[name + "_odd_re"] = q.real
            row[name + "_odd_im"] = q.imag
            row[name + "_odd_relative"] = score.rms(odd) / score.rms(even)
        for name, x, y in zip(("even", "odd"), u.T, v.T, strict=True):
            cos, coh, phase = waves.alignment(x, y)
            row.update(
                {
                    name + "_rms": score.rms(x),
                    name + "_ref": score.rms(y),
                    name + "_rel_l2": score.norm_error(x, y),
                    name + "_cosine": cos,
                    name + "_coherence": coh,
                    name + "_phase_deg": phase,
                }
            )
        yield row


def stationary(tag, velocities, n, k):
    target = pair.split(operator.coefficients(velocities["kinetic"], k).sum(-1))
    for field, v in velocities.items():
        results = {
            key: pair.split(operator.coefficients(v, w).sum(-1))
            for key, w in substitutions(n, k).items()
        }
        np.testing.assert_allclose(
            results["even"] + results["odd"],
            results["model"] + results["kinetic"],
            rtol=0.0,
            atol=2.0e-12,
        )
        for pattern, value in results.items():
            for i, ch in enumerate("cd"):
                c, coh, angle = waves.alignment(value[i], target[i])
                yield tag | {
                    "velocity": field,
                    "density": pattern,
                    "channel": ch,
                    "rel_l2": score.norm_error(value[i], target[i]),
                    "cosine": c,
                    "coherence": coh,
                    "phase_deg": angle,
                    "rms_us": score.rms(value[i]) * start.CS * 1e-6,
                }


def measure(root, job, source, dest):
    inputs.guard(root, job, source, dest, Path(__file__).parent)
    plan, _, folder = response.checked(job, {reduce.REV})
    files = plan["files"]
    program = "".join(
        v for k, v in sorted(files.items()) if not k.startswith(("input/", "geometry/"))
    )
    require(hashlib.sha256(program.encode()).hexdigest() == reduce.PIN, "wrong solver")
    with (source / "scores.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["scheme"] == "N" and r["paired"] == "1"]
    require(sorted(r["sub"] for r in refs) == ["1000", "2000"], "both controls required")
    g, snaps = cases.load(root, "00194", 24)
    raw = cases.packet(g, initial(snaps[4][1], "radial"))
    require(
        hashlib.sha256(raw).hexdigest() == files[str(run.paths(run.STARTS[0])[0])],
        "original packet",
    )
    origin = np.frombuffer(raw, "<f8", offset=36 * 16 * 20 * 8).reshape(2, 36, 16, 24, 8, 6)
    geo = chart.nodal(g)
    tables = {"swaps": [], "slopes": [], "charge": [], "sources": []}
    for frame in (4, 5):
        time, dg = snaps[frame]
        k, ion, phi = dg[[0, 1, 8]].swapaxes(2, 3) @ cases._basis()
        planes = reference.real_corners(geo[..., 0], chart.polarization(g), ion - k, free_ends=True)
        reconstructed = remap(planes) @ reference.HATS
        for sub in (2000, 1000):
            d = folder / run.name((*run.STARTS[0], "N", sub))
            inputs.guard(d)
            tag = {"frame": frame, "sub": sub, "time_us": time * 1.0e6}
            filename = "origin.f64" if frame == 4 else "potential.f64"
            p = np.fromfile(d / filename, "<f8").reshape(36, 16, 24, 8)
            f = origin if frame == 4 else np.fromfile(d / "final.f64", "<f8").reshape(audit.SHAPE)
            n = f[0, :2, ..., 0]
            velocities = {
                name: operator.velocity(geo[:2], potential[:2])
                for name, potential in [
                    ("model", p),
                    ("reconstructed", reconstructed),
                    ("kinetic", phi),
                ]
            }
            for key, idx in [("x0", 0), ("x1", 1), ("both", slice(None))]:
                true = velocities["kinetic"][idx]
                model = velocities["model"][idx]
                fixed = velocities["reconstructed"][idx]
                tables["charge"].append(
                    tag
                    | {
                        "part": key,
                        "model_error": score.norm_error(model, true),
                        "solve_error": score.norm_error(fixed, true),
                        "evolved_charge_effect": np.linalg.norm(model - fixed)
                        / np.linalg.norm(true),
                        "model_cosine": waves.alignment(model, true)[0],
                        "solve_cosine": waves.alignment(fixed, true)[0],
                    }
                )
            if frame == 5:
                rho = (f[1, ..., 0] - f[0, ..., 0]).mean(axis=2)
                measured = (ion - k).mean(axis=2)
                tables["sources"].extend(charge.attribution(tag, g, geo, rho, measured, velocities))
            tables["slopes"].extend(patterns(tag, n, k[:2]))
            tables["swaps"].extend(stationary(tag, velocities, n, k[:2]))
    response.output(dest, tables)


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
