"""Offline field control: bilinear perpendicular basis, same lumped parallel connection."""

import numpy as np
from scipy.linalg import solve_banded

from gyrofluid import start


def mesh(ny):
    if ny not in (24, 48):
        raise ValueError("outside the two native grids")
    nx, base, nz = start.GRID
    dx, dy, _ = start.STEP
    return nx, ny, nz, dx, dy * (base / ny)


def perpendicular(g, coeffs):
    """Four density coefficients divided by sqrt(8): 1,x,y,xy. Solve each z face."""
    nx, ny, nz, dx, _ = mesh(coeffs.shape[1])
    if g.shape != (20, nx, nz) or coeffs.shape != (nx, ny, nz, 4) or not np.isfinite(coeffs).all():
        raise ValueError("invalid charge")
    # Keep the original z load, including the same two-node shift at the lower end.
    q = 0.5 * g[0, :, None, :, None] * coeffs
    load = np.zeros((nx, ny, nz + 1, 4))
    load[:, :, :-1] += q
    load[:, :, 1:] += q
    load[12:, :, 0] *= 2
    load[12:, :, -1] *= 2

    def shift(a, i, direction):
        r = 0.23018279736 + (i + 0.5) * dx - 0.04
        y = 1.5 * (1.2 + 1.4 * (r / 0.23018279736) ** 2) * ny
        offset = int(y)
        return (1 - (y - offset)) * np.roll(a, direction * offset, axis=0) + (y - offset) * np.roll(
            a, direction * (offset + 1), axis=0
        )

    for i in range(12):
        load[i, :, -1] += shift(load[i, :, 0], i, 1)
        load[i, :, 0] = 0
    out = planes(g, load)
    for i in range(12):
        out[i, :, 0] = shift(out[i, :, -1], i, -1)
    return 0.5 * (out[:, :, :-1] + out[:, :, 1:])


def planes(g, load):
    """Solve given the four J-weighted in-plane loads on each z node, before any twist."""
    nx, ny, nz, dx, dy = mesh(load.shape[1])
    if load.shape != (nx, ny, nz + 1, 4) or not np.isfinite(load).all():
        raise ValueError("invalid plane load")
    rho = np.fft.rfft(load, axis=1)
    result = np.zeros(rho.shape[:-1], dtype=complex)
    mass = np.zeros((3, nx + 1), dtype=complex)
    for k in range(ny // 2 + 1):
        angle = 2 * np.pi * k / ny
        e = np.exp(-1j * angle)
        # Integrate each linear nodal hat against constant and odd DG modes.
        even = (1 + e) / 2
        odd = (e - 1) / (2 * np.sqrt(3))
        wave = np.sin(angle) / dy
        lap = 4 * (np.sin(angle / 2) / dy) ** 2
        for z in range(nz + 1):
            a, b, c = 0.5 * (g[14:17, :, max(0, z - 1)] + g[14:17, :, min(nz - 1, z)])
            f, x, y, xy = rho[:, k, z].T
            avg = even * f + odd * y
            slope = (even * x + odd * xy) / np.sqrt(3)
            rhs = np.zeros(nx + 1, dtype=complex)
            rhs[:-1] += 0.5 * (avg - slope)
            rhs[1:] += 0.5 * (avg + slope)
            # Cell-constant J epsilon metric. Exact integral in x and y.
            ax = a * (2 + np.cos(angle)) / (3 * dx**2)
            diag = ax + c * lap / 3
            upper = -ax + c * lap / 6 - 1j * b * wave / dx
            mass[:] = 0
            mass[1, :-1] += diag
            mass[1, 1:] += diag
            mass[0, 1:] = upper
            mass[2, :-1] = upper.conj()
            for node in (0, 12, nx) if z in (0, nz) else (0, nx):
                rhs[node] = 0
                mass[1, node] = 1
                if node > 0:
                    mass[0, node] = mass[2, node - 1] = 0
                if node < nx:
                    mass[2, node] = mass[0, node + 1] = 0
            phi = solve_banded((1, 1), mass, rhs)
            result[:, k, z] = 0.5 * (phi[1:] + phi[:-1]) * even.conjugate()
    return np.fft.irfft(result, axis=1)
