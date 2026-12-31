"""Synthetic Gauss-grid checks for the all8 Q1 field closure."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.ladder import bilinear, parallel, slope

S = np.sqrt(3)
X, Y, Z = np.where(np.arange(8) & np.array([[1], [2], [4]]), 1.0, -1.0)
# Native ladder order differs from bit order for z and xy.
BASIS = np.stack([np.ones(8), X, Y, Z, X * Y, X * Z, Y * Z, X * Y * Z])


def traces(phi, bit):
    positive = (np.arange(phi.shape[-1]) & bit) != 0
    left, right = phi[..., ~positive], phi[..., positive]
    mid = (right + left) / 2
    delta = S * (right - left) / 2
    return mid - delta, mid + delta


def check_faces(phi):
    def same(a, b):
        np.testing.assert_allclose(a, b, atol=2e-17, rtol=0)

    left, right = traces(phi, 1)
    same(left[0], 0)
    same(right[-1], 0)
    # Adjacent closed x cells use different offsets on the lower z face.
    same(left[1:, :, 1:], right[:-1, :, 1:])
    same(left[12:, :, 0], right[11:-1, :, 0])
    left, right = traces(phi, 2)
    same(left, np.roll(right, 1, axis=1))
    lo, hi = traces(phi, 4)
    same(lo[:, :, 1:], hi[:, :, :-1])
    for face in (lo[:, :, 0], hi[:, :, -1]):
        same(traces(face, 1)[0][12], 0)
    ny = phi.shape[1]
    for x in range(12):
        r = 0.23018279736 + (x + 0.5) * start.STEP[0] - 0.04
        shift = 1.5 * (1.2 + 1.4 * (r / 0.23018279736) ** 2) * ny
        d = int(shift)
        top = hi[x, :, -1]
        f = shift - d
        same(lo[x, :, 0], (1 - f) * np.roll(top, -d, 0) + f * np.roll(top, -d - 1, 0))


def check_nyquist(g, phi):
    # A pure alternating y-odd charge with J*q_y = -sqrt(3)*(-1)^y gives
    # unit alternating nodal load. Its potential is invisible in cell means.
    nx, ny, _, dx, dy = bilinear.mesh(phi.shape[1])
    xx, _, yy = g[14:17, :, :2].mean(axis=-1)  # z node 1
    diag = xx / (3 * dx**2) + 4 * yy / (3 * dy**2)
    upper = -xx / (3 * dx**2) + 2 * yy / (3 * dy**2)
    mat = np.diag(diag[1:] + diag[:-1]) + np.diag(upper[1:-1], 1) + np.diag(upper[1:-1], -1)
    nodes = np.pad(np.linalg.solve(mat, np.ones(nx - 1)), 1)
    x = (nodes[:-1] + nodes[1:])[:, None] / 2 + np.diff(nodes)[:, None] * X[:4] / (2 * S)
    ref = x[:, None] * (-1.0) ** np.arange(ny)[:, None] * (-Y[:4] / S)
    np.testing.assert_allclose(traces(phi, 4)[0][:, :, 1], ref, atol=2e-17, rtol=1e-10)


@pytest.mark.parametrize("ny", [24, 48])
def test_poisson_all8(tmp_path, ny):
    if not shutil.which("c++"):
        pytest.skip("C++17 required")
    source = Path(start.__file__).parent / "spatial" / "check_poisson.cpp"
    exe = tmp_path / "check_poisson"
    flags = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-DGF_TEST", f"-DGF_DRIVE_Y={ny}"]
    subprocess.run(["c++", *flags, source, "-o", exe], check=True)

    rng = np.random.default_rng(741)
    nx, _, nz = start.GRID
    g = np.zeros((20, nx, nz))
    g[0] = rng.uniform(0.5, 2, (nx, nz))
    g[[14, 16]] = rng.uniform(1, 2, (2, nx, nz))
    g[15] = rng.uniform(-0.7, 0.7, (nx, nz))
    coeff = rng.normal(size=(nx, ny, nz, 8))
    charge = coeff @ BASIS
    alternating = -S * (-1.0) ** np.arange(ny)[:, None, None] * Y / g[0, :, None, :, None]
    wire = g.transpose(1, 2, 0).tobytes() + b"".join(
        q.swapaxes(1, 2).tobytes() for q in (charge, alternating)
    )
    raw = subprocess.check_output([exe], input=wire)
    phi, pure = np.frombuffer(raw, dtype=np.float64).reshape(2, nx, nz, ny, 8).swapaxes(2, 3)

    mean = parallel.projected(g, coeff, "all8")
    np.testing.assert_allclose(phi.mean(axis=-1), mean, rtol=1e-10, atol=2e-17)
    odd = phi @ Y / 8
    for k in (1, ny // 2 - 1):
        target = slope.factors(k, ny)["continuous"] * slope.mode(mean, k)
        np.testing.assert_allclose(slope.mode(odd, k), target, rtol=1e-10, atol=2e-17)
    check_faces(phi)
    check_nyquist(g, pure)
