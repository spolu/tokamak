"""Independent real-space Q1 plane assembly, without FFTs or a tridiagonal solver."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from gyrofluid import start
from gyrofluid.geometric import chart
from gyrofluid.spatial import cases

NX, _, NZ = start.GRID
LCFS = 12
BITS = (np.arange(8)[:, None] >> np.arange(3)) & 1
SIGNS = 2 * BITS - 1
HATS = np.prod((1 + SIGNS[:, None] * SIGNS[None] / np.sqrt(3)) / 2, axis=-1)


def plane(metric, rhs, ends):
    """Integrate grad(hat_i) D grad(hat_j) over each cell, with periodic y IDs."""
    ny = rhs.shape[1]
    dx, dy, _ = start.STEP
    dy *= start.GRID[1] / ny
    tensor = metric[:, [0, 1, 1, 2]].reshape(NX, 2, 2)
    stiffness = np.zeros((NX, 4, 4))
    sx, sy = SIGNS[:4, :2].T
    for u, v in SIGNS[:4, :2] / np.sqrt(3):
        grad = np.stack([sx * (1 + sy * v) / (2 * dx), sy * (1 + sx * u) / (2 * dy)])
        stiffness += grad.T @ tensor @ grad / 4
    x, y = np.indices((NX, ny))
    ids = np.stack([(x + i) * ny + (y + j) % ny for i, j in BITS[:4, :2]], axis=-1)
    row, col = np.broadcast_arrays(ids[..., :, None], ids[..., None, :])
    values = np.broadcast_to(stiffness[:, None], row.shape)
    matrix = sparse.coo_matrix((values.ravel(), (row.ravel(), col.ravel()))).tocsr()
    free = np.ones_like(rhs, dtype=bool)
    free[[0, NX]] = False
    if ends:
        free[LCFS] = False
    result = np.zeros_like(rhs)
    result[free] = spsolve(matrix[free.ravel()][:, free.ravel()], rhs[free])
    return result


def real_corners(jac, metric, charge, *, free_ends=False):
    ny = charge.shape[2]
    local = (charge * jac[:, :, None, :]) @ HATS / 8
    load = np.zeros((NZ + 1, NX + 1, ny))
    for i, (x, y, z) in enumerate(BITS):
        load[z : z + NZ, x : x + NX] += np.roll(local[..., i].swapaxes(0, 1), y, axis=-1)
    mass = np.zeros((NZ + 1, NZ + 1))
    for z in range(NZ):
        mass[z : z + 2, z : z + 2] += np.array([[2, 1], [1, 2]]) / 6
    projected = np.linalg.solve(mass, load.reshape(NZ + 1, -1)).reshape(load.shape)
    nodes = np.stack([plane(metric[:, z], rhs, z in (0, NZ)) for z, rhs in enumerate(projected)])
    corners = np.empty_like(charge)
    for i, (x, y, z) in enumerate(BITS):
        values = nodes[z : z + NZ, x : x + NX].swapaxes(0, 1)
        corners[..., i] = np.roll(values, -y, axis=-1)
    if free_ends:
        return corners
    for x in range(LCFS):
        r = 1 + ((x + 0.5) * start.STEP[0] - 0.04) / 0.23018279736
        shift = 1.5 * (1.2 + 1.4 * r**2) * ny
        d = int(shift)
        top = corners[x, -1, :, 4:]
        f = shift - d
        corners[x, 0, :, :4] = (1 - f) * np.roll(top, -d, 0) + f * np.roll(top, -d - 1, 0)
    return corners


def projected(g, charge):
    """Native modal order, coefficients divided by √8, in and out."""
    rho = (charge @ cases._basis()).swapaxes(1, 2)
    corners = real_corners(chart.nodal(g)[..., 0], chart.polarization(g), rho)
    values = (corners @ HATS.T).swapaxes(1, 2)
    return values @ cases._basis().T / 8
