"""Independent physical-space checks on the two field maps and the modal ledger."""

import re

import numpy as np

from gyrofluid import inputs, start
from gyrofluid.flux import origin, pair
from gyrofluid.geometric import chart
from gyrofluid.slope import connection, effects, ledger
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require
from gyrofluid.twist import reference as twist

MODES = ("mean", "x", "y", "z", "xy", "xz", "yz", "xyz")
ODD = [2, 4, 6, 7]
BASIS = cases._basis()
POLYNOMIAL = (11, 2, 16, 8, 60)
COUPLING = (11, 16, 2, 8, 2, 8)


def corners(free, scheme):
    if scheme == "N":
        return twist.corners(free, "N")
    require(scheme == "P" and free.shape == (36, 16, 24, 8), "unknown map")
    # C++ integrates nodal hats into receiver corners. This check converts to
    # Gauss samples, projects modal donor coefficients, then extrapolates.
    b = connection.BASIS
    vertices = cases._basis(3)[[0, 1, 2, 4], :4]
    result = free.copy()
    for i in range(12):
        top = free[i, -1, :, 4:] @ vertices.T / np.array([4.0, 12.0, 12.0, 36.0]) @ b
        bot = connection.project(top, twist.shift(i), twist.shift(i + 1))
        result[i, 0, :, :4] = bot @ b.T / 4 @ vertices
    return result


def project(terms):
    return np.einsum("...ij,ki->...kj", terms, BASIS) / 8


def transport(geo, n, phi):
    """Rebuild each column by isolating one input, multiplying at Gauss sites,
    and applying the actual two y-face traces and weak volume derivative.
    """
    v = np.cross(geo[:, :, None, :, 3:6], origin.gradient(phi))[..., 1] / geo[:, :, None, :, 0]
    v = v.mean(2, keepdims=True)
    modes = pair.split(n @ BASIS.T / 8)
    result = np.zeros(COUPLING[1:], complex)
    for i in range(2):
        for k in range(8):
            mode = modes[i, ..., k, None] * BASIS[k]
            flux = v * np.stack([mode, mode if i == 0 else -mode]) / np.sqrt(2)
            q = (origin.trace(flux, 1, 1) + np.roll(origin.trace(flux, 1, -1), -1, axis=2)) / 2
            a = np.roll(q, 1, axis=2)
            mean = (a - q) / start.STEP[1]
            odd = (
                np.sqrt(3)
                * (flux[..., ledger.LOW] + flux[..., ledger.LOW + 2] - q - a)
                / start.STEP[1]
            )
            rate = np.empty_like(flux)
            rate[..., ledger.LOW] = mean - odd
            rate[..., ledger.LOW + 2] = mean + odd
            result[..., i, k] = pair.split(ledger.harmonic(rate @ BASIS.T / 8)).swapaxes(0, 1)
    return result


def check(poly, mat, old):
    require(
        poly.shape == POLYNOMIAL
        and mat.shape == COUPLING
        and np.isfinite(poly).all()
        and np.isfinite(mat).all(),
        "bad ledger",
    )
    require(not poly[..., 58].any(), "unexpected transfer")
    np.testing.assert_allclose(poly[..., :59].sum(-1), poly[..., 59], atol=2.0e-11, rtol=1.0e-10)
    np.testing.assert_allclose(poly[..., 0, :], old[..., 0, :], rtol=1e-10, atol=1.0e-12)
    np.testing.assert_allclose(poly[:, :, :, ODD, :], effects.pieces(old), rtol=1e-10, atol=1.0e-12)
    expected = np.stack([pair.split(b[..., 25] + b[..., 49]).swapaxes(0, 1) for b in poly])
    actual = mat.sum(axis=(-2, -1))
    np.testing.assert_allclose(actual, expected, rtol=1.0e-10, atol=2.0e-11)
    return abs(actual - expected).max()


def load(folder, sub, it, pending, g, packet, phi, *, first_jump=None):
    inputs.guard(folder)
    old, stats = ledger.load(folder, "N", sub, it, pending)
    (calls,) = re.findall(r"^COUPLING (\d+)$", (folder / "run.log").read_text(), re.MULTILINE)
    require(int(calls) == 3 * it + pending, "stage mismatch")
    poly = np.fromfile(folder / "polynomial.f64", "<c16").reshape(POLYNOMIAL)
    mat = np.fromfile(folder / "coupling.f64", "<c16").reshape(COUPLING)
    last = (10 * it + sub - 1) // sub
    require(not poly[1 + last :].any() and not mat[1 + last :].any(), "future increments")
    stats["matrix_sum"] = check(poly, mat, old)
    direct = ledger.reference(g, packet, phi, project=project)
    if first_jump is not None:
        require(first_jump.shape == direct[..., 13].shape, "wrong first face")
        direct[..., 13] = first_jump
    split = transport(chart.nodal(g)[:2], packet[0, :2, ..., 0], phi[:2])
    stats["initial_ledger"] = abs(poly[0, ..., :58] - direct).max()
    stats["initial_matrix"] = abs(mat[0] - split).max()
    require(max(stats["initial_matrix"], stats["initial_ledger"]) < 1.0e-10, "origin mismatch")
    return poly, mat, stats
