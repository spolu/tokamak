"""Static Miller geometry from the previous chart, independent of the plasma state."""

import numpy as np

from gyrofluid import start
from gyrofluid.limiter import drop

SX, SZ = np.array([np.where(np.arange(8) & bit, 1.0, -1.0) for bit in (1, 4)])
ROOT = 2 * np.sqrt(3.0)


def interpolate(u, *, periodic=True):
    """Match the cell mean; infer x, z, xz coefficients. Return Gauss values and derivatives."""
    dx, _, dz = start.STEP
    if u.shape != (36, 16) or not np.isfinite(u).all():
        raise ValueError("invalid static scalar")
    z = (
        np.diff(drop.periodic(u), axis=1) if periodic else np.gradient(u, axis=1, edge_order=2)
    ) / ROOT
    x = np.gradient(u, axis=0, edge_order=2) / ROOT
    xz = np.gradient(z, axis=0, edge_order=2) / ROOT
    u0 = u[..., None] + SX * x[..., None] + SZ * z[..., None] + (SX * SZ) * xz[..., None]
    return (
        u0,
        (x[..., None] + SZ * xz[..., None]) * (ROOT / dx),
        (z[..., None] + SX * xz[..., None]) * (ROOT / dz),
    )


def polarization(g):
    """Retain the old plane anisotropy and shear; change the positive scalar weight."""
    t = g[14:17]
    a = np.pad(t, ((0, 0), (0, 0), (1, 1)), mode="edge")
    old = 0.5 * (a[..., 1:] + a[..., :-1])
    target = drop.periodic(t[0])
    if not np.isfinite(old).all() or np.any(old[0] <= 0) or not np.all(target > 0):
        raise ValueError("bad radial polarization")
    xx, xy, yy = old * (target / old[0])[None]
    if not np.all(np.isfinite(xx * yy) & (xx * yy > xy**2)):
        raise ValueError("indefinite polarization")
    return np.stack((xx, xy, yy), axis=-1)


def nodal(g):
    if g.shape != (20, 36, 16) or not np.isfinite(g).all():
        raise ValueError("invalid static packet")
    out = np.repeat(g[..., None], 8, axis=-1)
    j = interpolate(g[0])[0]
    B, dBx, dBz = interpolate(g[1])
    # E=ρ₀ b_i/B. Its covariant x component contains nonperiodic shear.
    ex, _, ex_z = interpolate(g[3], periodic=False)
    ey, ey_x, ey_z = interpolate(g[4])
    ez, ez_x, _ = interpolate(g[5])
    if not np.all((j > 0) & (B > 0) & (ez > 0)):
        raise ValueError("nonpositive transport geometry")
    line = start.RHO * j / (B * ez)
    r, s = dBx / B, dBz / B
    grad = np.stack((ey * s, ez * r - ex * s, -ey * r))
    curl = np.stack((-ey_z, ex_z - ez_x, ey_x))
    out[:6] = np.stack((j, B, line, ex, ey, ez))
    out[6:9] = curl - grad
    out[9:12] = grad
    out[12:14] = np.stack((r, s))
    # Polarization uses a separate plane array. Core and recycling
    # densities remain constant per cell, preserving their normalization.
    np.testing.assert_allclose(
        out[[0, 1, 3, 4, 5]].mean(axis=-1), g[[0, 1, 3, 4, 5]], rtol=2.0e-15, atol=2.0e-15
    )
    np.testing.assert_allclose(grad[0] * r + grad[2] * s, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(line * B * ez, start.RHO * j, rtol=1.0e-14)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite geometry")
    return np.moveaxis(out, 0, -1)


def packet(g):
    return b"".join(
        v.astype("<f8", copy=False).tobytes()
        for v in (g.transpose(1, 2, 0), nodal(g), polarization(g))
    )
