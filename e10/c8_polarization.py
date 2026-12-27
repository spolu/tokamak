"""A common cell-average polarization test, not the native gyrokinetic field solve."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import e5_inputs, exports
from freerun import fidelity, inputs

from e0.omega import POLARIZATION
from e0.physics import EV

from . import c8, probe


def polarization(phi, jac, gij, dx, dy):
    """Approximate (n_i - n_e) = -ε_pol div_perp(grad_perp φ) / e on each x,y plane.

    At each face use the adjacent-cell mean metric times the two-point normal
    difference plus the mean tangential centered difference. Return x=1..34;
    radial stencil endpoints never enter as periodic neighbors of a scored cell.
    """
    xx, xy, yy = [jac * gij[j] for j in (0, 1, 3)]

    def average(a, axis):
        return (a + np.roll(a, -1, axis=axis)) / 2

    def divergence(axis, spacing, normal, other, other_spacing):
        direct = (np.roll(phi, -1, axis=axis) - phi) / spacing
        cross = probe.centered(phi, other, other_spacing)
        flux = average(normal, axis) * direct + average(xy, axis) * average(cross, axis)
        return (flux - np.roll(flux, 1, axis=axis)) / spacing

    lap = divergence(-3, dx, xx, -2, dy) + divergence(-2, dy, yy, -3, dx)
    return (-POLARIZATION / EV * lap / jac)[..., 1:-1, :, :]


def stats(x, y):
    """No fitted coefficient; compare the signed relation and relative amplitude."""
    q, p = np.linalg.norm(x), np.linalg.norm(y)
    c8.require(min(q, p) > 0 and np.isfinite(q + p), "Undefined comparison")
    return {
        "cosine": float(np.sum(x * y) / (q * p)),
        "shifted": float(np.sum(x * np.roll(y, 6, axis=-2)) / (q * p)),
        "rms_ratio": float(p / q),
        "relative_error": float(np.linalg.norm(x - y) / q),
    }


def measure(fields, geo):
    dx, dy = [np.diff(geo[k]) for k in ("x", "y")]
    for spacing in (dx, dy):
        np.testing.assert_allclose(spacing, spacing[0])
    jac = geo["jacobgeo"].astype(float)
    gij = geo["gij"].astype(float)
    c8.require(np.all(jac > 0) and fields.shape == (101, 3, 36, 24, 16), "Grid or clock")
    charge = probe.fluctuations(fields[:, 1, 1:-1] - fields[:, 0, 1:-1])
    polar = probe.fluctuations(polarization(fields[:, 2], jac, gij, dx[0], dy[0]))
    values = {}
    for region, sl in probe.REGIONS.items():
        ix = slice(sl.start - 1, sl.stop - 1)
        x, y = charge[:, ix], polar[:, ix]
        values[region] = {
            "level": stats(x[1:], y[1:]),
            "step": stats(np.diff(x, axis=0), np.diff(y, axis=0)),
        }
    return values


def run(root, out):
    c8.guard(root, out)
    files = c8.archive(root)
    path = root / "xls5/post/evidence/panel/scales.json"
    exports.verify_file(path, files["panel/scales.json"])
    scale = e5_inputs.restore_scales(json.loads(path.read_bytes())).fields
    cases = exports.cohort("validation")
    receipts = root / "h1/receipts"
    markers = inputs.prepare(receipts).validation
    proofs = fidelity.tails(root / "fig11", cases)
    result = {}
    channels = [0, 1, 8]
    for case, marker in zip(cases, markers, strict=True):
        c8.guard(root, out)
        history = fidelity.window(receipts, root / "fig11", case, marker, proofs[case.sid])
        truth = history.fields[-101:, channels].astype(float)
        forecast = c8.warm(root, files, history)[:, channels].astype(float)
        forecast *= scale.std[channels, None, None, None]
        forecast += scale.mean[channels, None, None, None]
        with np.load(receipts / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            result[case.sid] = {
                "solver": measure(truth, g),
                "model": measure(np.concatenate((truth[:1], forecast)), g),
            }
    with out.open("x") as f:
        json.dump({"checkpoint": c8.CHECKPOINT, "runs": result}, f, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
