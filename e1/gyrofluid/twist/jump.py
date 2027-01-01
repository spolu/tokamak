"""Independent Q1 corner-gradient and real-space binormal number flux diagnostic."""

import csv
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.buffer import probes, reduce
from gyrofluid.geometric import chart, reference
from gyrofluid.inner import audit
from gyrofluid.ladder.cases import verify
from gyrofluid.spatial.score import require
from gyrofluid.twist import run


def gradients(axis):
    """Matrix rows are quadrature nodes and columns are corner hats."""
    directions = reference.SIGNS
    values = np.ones((8, 8))
    for i in range(3):
        if axis == i:
            values *= directions[None, :, i] / start.STEP[i]
        else:
            values *= (1 + np.outer(directions[:, i], directions[:, i]) / np.sqrt(3)) / 2
    return values


def component(free, upper):
    """Evaluate both copies of each donor on a periodic grid, then split the jump."""
    result = np.zeros((12, 24, 8))
    j = 4 if upper else 0
    z = 0 if upper else -1
    grid = np.arange(24)
    for i in range(1, 12):
        src = free[i, z, :, 4 - j]
        values = []
        for a in (i - 0.5, i + 0.5):
            q = 1.2 + 1.4 * ((0.23018279736 - 0.04 + a * start.STEP[0]) / 0.23018279736) ** 2
            points = (grid + (-36 if upper else 36) * q) % 24
            values.append(np.interp(points, np.arange(25), np.r_[src, src[0]]))
        half = (values[0] - values[1]) * 0.5
        for b in (0, 1):
            result[i - 1, :, j + 2 * b + 1] = np.roll(half, -b)
            result[i, :, j + 2 * b] = -np.roll(half, -b)
    return result


def divergence(flux, jac):
    """Flux [x,y,node], y-independent J [x,node]. Volume tests cancel exactly."""
    left = flux[:, :, [0, 1, 4, 5]]
    right = flux[:, :, [2, 3, 6, 7]]
    center = (left + right) * 0.5
    slope = (right - left) * np.sqrt(3) / 2
    face = 0.5 * (center + slope + np.roll(center - slope, -1, axis=1))
    scale = start.STEP[1] * jac[:, None, [0, 1, 4, 5]]
    return ((np.roll(face, 1, axis=1) - face) / scale).mean(axis=-1) * start.CS * 1.0e-6


def rates(states, free, geometry, k, upper):
    z = -1 if upper else 0
    chart0 = geometry[:12, z]
    j = chart0[..., 0]
    np.testing.assert_array_equal(j, j[:, np.arange(8) ^ 2])
    # Use direct trigonometric projection, not the existing FFT routines.
    a = (states[0][0, ..., 0] - states[1][0, ..., 0]).mean(-1) * 0.5
    angle = 2 * np.pi * k * (np.arange(24) + 0.5) / 24
    basis = np.exp(-1j * angle) / 24
    n = a @ basis
    weight = n[:12, z].conj() / np.vdot(n, n).real
    parts = np.stack([component(v, upper) for v in free])
    densities = np.stack([state[0, :12, z, :, 0:8, 0] for state in states])
    mean = densities.mean(axis=(0, 2))[:, None, :]
    rows = {}
    for name, i, mag in [("dx", 0, chart0[..., 5]), ("dz", 2, -chart0[..., 3])]:
        field = (parts @ gradients(i).T) * mag[:, None, :]
        flux = (field[0] * densities[0] - field[1] * densities[1]) * 0.5
        for prefix, term in [("", flux), ("zonal_", mean * (field[0] - field[1]) * 0.5)]:
            dn = divergence(term, j) @ basis
            rows[prefix + name] = float((weight @ dn).real)
    rows["direct"] = rows["dx"] + rows["dz"]
    rows["zonal"] = rows["zonal_dx"] + rows["zonal_dz"]
    return rows


def measure(root, prior, inner, buffer, rate, dest):
    inputs.guard(root, prior, inner, buffer, rate, dest, Path(__file__).parent)
    folder, _, _ = reduce.archive(root, prior, inner, buffer)
    with (rate / "tendency.csv").open() as f:
        table = list(csv.DictReader(f))
    results = []
    for sid, peak in run.TARGET.items():
        g = verify(root, sid)[0]
        geo = chart.nodal(g)
        for k in (4, peak):
            for f, sub in probes.SETTINGS:
                states = []
                free = []
                for sign in ("plus", "minus"):
                    path = folder / run.name((sid, f"k{k}_{f}_{sign}", 0, "P", sub))
                    inputs.guard(path)
                    q = np.fromfile(path / "handoff.f64", "<f8").reshape(audit.SHAPE)
                    states.append(q)
                    charge = q[1, ..., 0] - q[0, ..., 0]
                    free.append(
                        reference.real_corners(
                            geo[..., 0], chart.polarization(g), charge, free_ends=True
                        )
                    )
                for arm in run.ARMS:
                    key = {"run": sid, "scheme": arm, "k": k, "factor": f, "sub": sub}
                    (row,) = [r for r in table if all(r[a] == str(b) for a, b in key.items())]
                    if arm in ("C", "T", "R"):
                        pieces = rates(states, free, geo, k, arm == "R")
                    else:
                        pieces = dict.fromkeys(
                            ("dx", "zonal_dx", "dz", "zonal_dz", "direct", "zonal"), 0.0
                        )
                    rate_y = float(row["jump_y"])
                    err = abs(rate_y - pieces["direct"])
                    require(err < 1.0e-4, "independent y lift")
                    results.append(key | pieces | {"dg": rate_y, "error": err})
    require(len(results) == 84, "wrong roster")
    response.output(dest, {"jump": results})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
