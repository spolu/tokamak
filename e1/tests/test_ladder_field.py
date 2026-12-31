"""Verify perpendicular weak solve by real-space quadrature and test the modal identities."""

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from gyrofluid import start
from gyrofluid.ladder import bilinear, closure, field, parallel, slope


def real_plane(g, q):
    """Assemble directly on periodic-y nodal cells; homogeneous radial Dirichlet boundaries."""
    dx, dy, _ = start.STEP
    nx, ny, _ = q.shape
    dy *= 24 / ny
    x, y = np.indices((nx, ny))
    idx = np.arange((nx + 1) * ny).reshape(nx + 1, ny)
    corners = np.stack([idx[x + i, (y + j) % ny] for i in range(2) for j in range(2)], axis=-1)
    mat = np.zeros((nx, 4, 4))
    src = np.zeros((nx, ny, 4))
    ex, ey = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)]).T
    for xi, eta in np.array([ex, ey]).T / np.sqrt(3):
        val = (1 + ex * xi) * (1 + ey * eta) / 4
        grad = np.stack((ex * (1 + ey * eta) / (2 * dx), ey * (1 + ex * xi) / (2 * dy)))
        f = q @ np.array([1, np.sqrt(3) * xi, np.sqrt(3) * eta, 3 * xi * eta])
        src += 0.25 * f[..., None] * val
        d = np.stack([[g[14], g[15]], [g[15], g[16]]]).transpose(2, 0, 1)
        mat += 0.25 * (grad.T @ d @ grad)
    row, col = np.broadcast_arrays(corners[..., None], corners[..., None, :])
    a = sparse.coo_matrix(
        (np.broadcast_to(mat[:, None], row.shape).ravel(), (row.ravel(), col.ravel()))
    ).tocsr()
    b = np.bincount(corners.ravel(), weights=src.ravel())
    v = np.zeros(idx.size)
    v[ny:-ny] = spsolve(a[ny:-ny, ny:-ny], b[ny:-ny])
    return v[corners].mean(axis=-1)


@pytest.mark.parametrize("ny", (24, 48))
def test_quadrature(ny):
    rng = np.random.default_rng(42)
    nx, _, nz = start.GRID
    g = np.zeros((20, nx, nz))
    g[0] = rng.uniform(0.5, 2.0, (nx, 1))
    g[14] = rng.uniform(1, 2, (nx, 1))
    g[15] = rng.uniform(-0.7, 0.7, (nx, 1))
    g[16] = rng.uniform(1, 2, (nx, 1))
    q = rng.normal(size=(nx, ny, nz, 4))
    q[:] = q[:, :, :1].copy()
    value = bilinear.perpendicular(g, q)
    with pytest.raises(ValueError):
        bilinear.mesh(36)
    ref = real_plane(g[..., 0], q[:, :, 0] * g[0, :, 0, None, None])
    np.testing.assert_allclose(value[..., 8], ref, rtol=3e-12, atol=1.0e-16)
    with pytest.raises(ValueError):
        bilinear.perpendicular(g, q[..., 0])
    with pytest.raises(ValueError):
        field.solve(g, q)


@pytest.mark.parametrize(("ny", "k"), [(24, 11), (24, 7), (48, 22), (48, 3)])
def test_continuous_shape(ny, k):
    node = np.sin(2 * np.pi * k * np.arange(ny) / ny)
    pairs = np.roll(node, -1)
    a = np.zeros((1, ny, 1, 3))
    a[0, :, 0, 0] = (pairs + node) / 2
    a[0, :, 0, 2] = (pairs - node) / (2 * np.sqrt(3))
    observed = {r["rule"]: r for r in slope.derivative(a, k)}
    assert observed["continuous"]["relative_l2"] < 3e-14
    assert observed["centered"]["ratio"] == pytest.approx(np.cos(np.pi * k / ny) ** 2)
    with pytest.raises(ValueError):
        slope.factors(ny // 2, ny)
    with pytest.raises(ValueError):
        slope.factors(0, ny)


def test_axial_reproduces_every_continuous_linear_field():
    rng = np.random.default_rng(229)
    nodes = rng.normal(size=(5, 4, 17, 4))
    q = np.concatenate(
        [0.5 * (nodes[:, :, 1:] + nodes[:, :, :-1]), np.diff(nodes, axis=2) / (2 * np.sqrt(3))],
        axis=3,
    )
    np.testing.assert_allclose(parallel.axial(q, consistent=True), nodes, atol=2.0e-15)
    assert np.max(abs(parallel.axial(q, consistent=False) - nodes)) > 0.1


def test_geometry_product():
    # A bilinear Jacobian permits an independent Gauss-node projection.
    x, z = np.indices((6, 7))
    j = 1 + 0.1 * x + 0.02 * z + 0.07 * x * z
    q = np.random.default_rng(738).normal(size=(6, 3, 7, 8))
    ref = np.zeros_like(q)
    for i in range(8):
        a, b, c = np.where(i & np.array([1, 2, 4]), 1.0, -1.0)
        s = np.array([1, a, b, a * b, c, a * c, b * c, a * b * c])
        u = x + a / (2 * np.sqrt(3))
        v = z + c / (2 * np.sqrt(3))
        val = 1 + 0.1 * u + 0.02 * v + 0.07 * u * v
        ref += (val[:, None, :] * (q @ s))[..., None] * s / 8
    np.testing.assert_allclose(parallel.weighted(j, q), ref, atol=4.0e-15)


def test_complex_scalar_bound():
    a = np.array([1 + 0j, 0, 1j])
    assert slope.oracle(a, 2j * a) < 1e-14
    assert slope.oracle(np.array([1.0, 1]), np.array([0, 2j])) == pytest.approx(1 / np.sqrt(2))
    assert slope.oracle(a, 0 * a) is None


def test_lift_diagnostics():
    # Normalized u=0, t=h=1, with nonzero ⟨v³⟩ and ⟨vw⟩.
    data = np.array([1, 0, 1, 1, 0.1, 0.2, 3, 1, 2, 1, 0.7, 0.8])[:, None]
    count, models = closure.fields(data)
    assert count == 0
    np.testing.assert_allclose(models[4].ravel(), [3, 1, 2, 0, 0, 0])
    np.testing.assert_allclose(models[6], data[6:])
    np.testing.assert_allclose(models[9], data[9:])
    data[2] = 0
    assert closure.fields(data) == (1, {})
