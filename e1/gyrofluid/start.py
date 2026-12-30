"""Pure frame-zero adapter for the autonomous four-moment problem. No forcing data."""

import json
from pathlib import Path

import numpy as np
from e0.physics import EV, MASS

from forecast import data, exports

from . import inputs

N0, T0, B0 = 2e19, 100.0, 1.129
CS = np.sqrt(EV * T0 / MASS["ion"])
MU = MASS["elc"] / MASS["ion"]
SPEED = CS / np.sqrt([MU, 1.0])
RHO = MASS["ion"] * CS / EV  # rho_s times B
GRID = (36, 24, 16)
STEP = (0.12 / 36, 0.18426927174562848 / 24, (2 * np.pi - 1e-10) / 16)
PILOT = ("00194", "00222")
VALID = ("00046", "00050", "00226", "00254")


def chart(g):
    for key, n, h in zip("xyz", GRID, STEP, strict=True):
        np.testing.assert_allclose(np.diff(g[key]), np.full(n, h), atol=1e-10, rtol=0)

    def axisym(key, components=None):
        f = g[key].astype(float)
        if components is not None:
            f = f[components]
        np.testing.assert_array_equal(np.ptp(f, axis=-2), 0)
        return f[..., 0, :]

    j, mag = axisym("jacobgeo"), axisym("bmag")
    bx, by, bz = axisym("b_i")
    # The perpendicular solve uses only xx, xy, yy. Unused xz has a one-ULP
    # binormal variation in 00046; require exact symmetry on every input used.
    xx, xy, yy = axisym("gij", [0, 1, 3])
    if np.any(np.minimum.reduce((j, mag, bz, xx, xx * yy - xy**2)) <= 0):
        raise ValueError("Invalid field-line chart")
    dx, dy, dz = STEP

    def dr(x):
        return np.gradient(x, dx, axis=0, edge_order=2)

    def ds(x):
        return np.gradient(x, dz, axis=1, edge_order=2)

    # Components of J curl b / B and J (b x grad ln B) / B.
    curl = np.stack((-ds(by), ds(bx) - dr(bz), dr(by))) * (RHO / mag)
    r, s = dr(np.log(mag)), ds(np.log(mag))
    drift = np.stack((by * s, bz * r - bx * s, -by * r)) * (RHO / mag)
    exb = np.stack((bx, by, bz)) * (RHO / mag)
    # Cell integrated Gaussians in x and z; y is uniform. Normalize in real volume.
    x = np.arange(36)[:, None] * dx
    z = (np.arange(16)[None, :] - 8) * dz
    from scipy.special import erf

    def patch(x0, z0, wx, wz):
        def integral(a, h, c, w):
            v = (a - c) / (np.sqrt(2) * w)
            return erf(v + h / (np.sqrt(2) * w)) - erf(v)

        y = integral(x, dx, x0, wx) * integral(z, dz, z0, wz)
        return y / ((y * j).sum() * 24 * dx * dy * dz)

    core = [patch(0, sign * 4 * dz, 0.0036, 16 * dz / 6) for sign in (1, -1)]
    recycle = patch(0.02, np.pi, 0.01, 0.05 * 16 * dz)
    pol = j * (1 + MU) * (RHO / B0) ** 2
    fields = np.stack(
        [j, mag, j / bz, *exb, *curl, *drift, r, s, pol * xx, pol * xy, pol * yy, *core, recycle]
    )
    if fields.shape != (20, 36, 16) or not np.isfinite(fields).all():
        raise ValueError("Invalid geometry")
    return fields


def normalize(frame):
    if frame.shape != (9, *GRID) or not np.isfinite(frame).all():
        raise ValueError("Bad frame")
    n, m, p, b = np.split(frame[:8].astype(float) / N0, 4)
    v = SPEED[:, None, None, None]
    u = b / (2 * v**2)
    q = np.stack((n, m / v, p / (2 * v**2) + u, u), axis=1)
    if (n <= 0).any() or (u <= 0).any() or (n * p <= m * m).any():
        raise ValueError("Non-realizable initial state")
    return q


def denormalize(q, phi):
    n, m, h, u = np.moveaxis(q, 1, 0)
    v = SPEED[:, None, None, None]
    return np.concatenate(
        [N0 * n, N0 * v * m, 2 * N0 * v**2 * (h - u), 2 * N0 * v**2 * u, T0 * phi[None]]
    )


def case_input(root, sid):
    if sid not in PILOT + VALID:
        raise ValueError("Outside 1 MW benchmark")
    pilot = sid in PILOT
    cases = exports.cohort("pilot" if pilot else "validation")
    (case,) = [c for c in cases if c.sid == sid and c.power == 1.0]
    base = root / ("inputs" if pilot else "eddies/inputs")
    path = base / case.prefix
    inputs.guard(path, path / "core", path / "extended", Path(__file__).parent)
    # Both repositories already have an independent, verified local marker.
    marker = root / "h1/receipts" / case.prefix / exports.MARKER
    inputs.guard(marker)
    if exports.verify(base, case) != exports.digest(marker):
        raise ValueError("E0 marker changed")
    a, b = (json.loads((path / k / "index.json").read_bytes()) for k in ("core", "extended"))
    clock = data.clock(a, b)
    if clock[0][0] != 0 or clock[1][0] != 0:
        raise ValueError("Not a cold start")
    cols, potential = data.columns(a, b)
    # These are the only field slices ever transferred into the integrator.
    core, extra = (
        np.load(path / k / "fields.npy", mmap_mode="r", allow_pickle=False)
        for k in ("core", "extended")
    )
    f0 = np.concatenate([extra[0, cols], core[0, potential][None]]).astype(float)
    with np.load(path / "core/geometry.npz", allow_pickle=False) as g:
        geo = chart(g)
    if not np.array_equal(f0[0], f0[1]) or np.max(abs(f0[8])) > 1e-6:
        raise ValueError("Inconsistent initial polarization")
    q = normalize(f0)
    np.testing.assert_allclose(denormalize(q, f0[8] / T0), f0, rtol=2e-15, atol=1e-11)
    return geo, q


def pack(geo, q):
    if geo.shape != (20, 36, 16) or q.shape != (2, 4, *GRID):
        raise ValueError("Wrong packing dimensions")
    return (
        geo.transpose(1, 2, 0).astype("<f8").tobytes()
        + q.transpose(0, 2, 4, 3, 1).astype("<f8").tobytes()
    )
