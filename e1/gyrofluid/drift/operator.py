"""Apply one common central DG stencil to fluid or kinetic snapshots. No evolution."""

import numpy as np

from gyrofluid import start
from gyrofluid.drift import run
from gyrofluid.flux import origin
from gyrofluid.geometric import chart
from gyrofluid.spatial.score import require

THETA = 2 * np.pi * 11 / 24
NAMES = ("shared_even", "shared_odd", "difference_even", "difference_odd")


def velocity(geometry, phi):
    """Mean coordinate velocity at each Gauss index [x,z,node], normalized by cs."""
    require(phi.shape == (2, 16, 24, 8), "potential layout")
    mean = phi.mean(axis=2)
    drift = np.cross(geometry[..., 3:6], origin.gradient(mean))
    return drift[..., 1] / geometry[..., 0]


def coefficients(v, n, scheme="N"):
    """Four contributions to normalized d/dτ of the one-sided k11 density."""
    require(v.shape == (2, 16, 8) and n.shape == (2, 16, 24, 8), "advection layout")
    a, b, _ = run.SCALES[scheme]
    common = v.mean(0)
    density = np.sqrt(2) * np.fft.rfft(n - n[:, :, :1], axis=2, norm="forward")[:, :, 11]
    sign = np.where(np.arange(8) & 2, 1, -1)
    result = []
    for flow in (a * common, b * (v - common)):
        product = density * flow
        even = product.mean(-1)
        odd = (product * sign).mean(-1)
        result.extend((-1j * np.sin(THETA) * even, -np.sqrt(3) * (1 - np.cos(THETA)) * odd))
    return np.stack(result, axis=-1) / start.STEP[1]


def scaled_origin(g, packet, phi, arm):
    """Real-space reference for all radial and binormal fluxes at initialization."""
    a, b, r = run.SCALES[arm]
    parts = origin.direct(g, packet, phi)
    y = np.stack([parts[x, "y", "zonal"] for x in range(2)])
    # Rebuild the edited y fluxes from the velocity, not by scaling the
    # already averaged density derivative (the shared part couples cells).
    geo = chart.nodal(g)[:2]
    v = velocity(geo, phi[:2])
    effective = a * v.mean(0) + b * (v - v.mean(0))
    n = packet[0, :2, ..., 0]
    q = effective[:, :, None] * n
    faces = (origin.trace(q, 1, 1) + np.roll(origin.trace(q, 1, -1), -1, axis=2)) / 2
    edited = (np.roll(faces, 1, axis=2) - faces).mean(-1) / start.STEP[1]
    if arm == "N":
        np.testing.assert_allclose(edited, y, atol=1e-10, rtol=0)
    for x in range(2):
        parts[x, "y", "zonal"] = edited[x]
    parts[1, "x12", "drive"] *= r
    return parts
