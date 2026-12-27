"""E10: angular integrals of radial drift diagnostics and exact mode accounting.

Arrays end in (radius, parallel cell, binormal cell). Time, if present, comes first.
Density units 1e20 m^-3, energy density kJ/m^3, velocity m/s, measure m^2.
"""

import numpy as np

from e0.physics import EV, MASS

from .alignment import MULT

RADII = (5, 11, 12, 26)
LCFS = 0.04
FACTOR = ("N", "V", "O", "A", "measure")
CHECKS = ("deck", "turn", "open", "archive", "y_only")


def geometry(geo, radii=RADII):
    """Use the Jacobian for a *contravariant* x flux, not a second area projection."""
    x, y, z = [geo[k].astype(float) for k in "xyz"]
    for edges, width, n in [(x, 0.12, 36), (y, 0.18426927174562848, 24), (z, 2 * np.pi, 16)]:
        np.testing.assert_allclose(np.diff(edges), np.full(n, width / n), atol=1e-10, rtol=0)
    np.testing.assert_allclose([x[12], z[8]], [LCFS, 0], atol=1e-10)
    idx = np.asarray(radii)
    if idx.ndim != 1 or idx.dtype.kind not in "iu" or not np.all((idx > 0) & (idx < len(x) - 2)):
        raise ValueError("Expected interior radial indices")
    center = (x[idx] + x[idx + 1]) / 2
    dy, dz = y[1] - y[0], z[1] - z[0]

    def ring(a):
        values = np.take(a, idx, axis=-3).astype(float)
        np.testing.assert_array_equal(np.ptp(values, axis=-2), 0)
        return values[..., 0, :, None]

    j, b = map(ring, (geo["jacobgeo"], geo["bmag"]))
    _, by, bz = ring(geo["b_i"])
    if np.any(j <= 0) or np.any(b <= 0):
        raise ValueError("Nonpositive geometry")
    # Miller r(x), q(r) and up/down symmetry in the input deck: alpha(±π,0)=∓πq.
    axis = 0.8727315068
    shift = 0.2
    major = 1.0968432365089495
    a = (axis - np.sqrt(axis * (axis - 2 * shift * (major - axis)))) / shift
    q = 1.2 + 1.4 * ((a + center - LCFS) / a) ** 2
    r0 = major + 0.02 - axis
    q0 = 1.2 + 1.4 * (r0 / a) ** 2
    np.testing.assert_allclose(q0 * (y[-1] - y[0]) / r0, 2 * np.pi / 3, atol=1e-10, rtol=0)
    return {
        "j": j,
        "b": b,
        "by": by,
        "bz": bz,
        "dy": dy,
        "dz": dz,
        "closed": center < LCFS,
        "q": q,
        "measure": 3 * (y[-1] - y[0]) * dz * j[..., 0],
    }


def translate(a, periods):
    """Evaluate the real periodic interpolant at y + periods*Ly, including Nyquist."""
    n = a.shape[-1]
    phase = np.exp(2j * np.pi * np.asarray(periods)[..., None] * np.arange(n // 2 + 1))
    if n % 2 == 0:
        phase[..., -1] = phase[..., -1].real
    return np.fft.irfft(np.fft.rfft(a) * phase, n=n)


def parallel(a, g, mode):
    d = np.gradient(a, g["dz"], axis=-2)
    if mode in ("archive", "open"):
        return d
    # The final revision samples the donor at target minus the specified shift.
    # Each deck callback uses a half turn. Test the full map identification separately.
    closed = g["closed"]
    amount = (3 if mode == "turn" else 1.5) * g["q"][closed]
    lo = a[..., closed, 0, :]
    hi = a[..., closed, -1, :]
    # Magnetic field is axisymmetric; no interpolation is needed there.
    lower = translate(hi, amount) if a.shape[-1] > 1 else hi
    upper = translate(lo, -amount) if a.shape[-1] > 1 else lo
    d[..., closed, 0, :] = (a[..., closed, 1, :] - lower) / (2 * g["dz"])
    d[..., closed, -1, :] = (upper - a[..., closed, -2, :]) / (2 * g["dz"])
    return d


def drift(phi, g, mode="deck"):
    if mode not in CHECKS:
        raise ValueError("Unknown stencil")
    b, j = g["b"], g["j"]
    dy = (np.roll(phi, -1, axis=-1) - np.roll(phi, 1, axis=-1)) / (2 * g["dy"])
    if mode == "archive":
        dy = np.gradient(phi, g["dy"], axis=-1)
    dz = 0.0 if mode == "y_only" else parallel(phi, g, mode)
    v = (g["by"] * dz - g["bz"] * dy) / (j * b)
    grad = g["by"] * parallel(b, g, mode) / (j * b**2)
    return v, grad


def modal(n, v, weight=None, *, audit=False):
    """Binormal covariance by mode and density/velocity/envelope/phase factors for k=1,2."""
    if n.shape != v.shape or n.shape[-1] != 24 or n.ndim < 2:
        raise ValueError("Expected matching binormal fields")
    w = np.full(24, 1 / 24) if weight is None else np.asarray(weight, dtype=float)
    np.testing.assert_allclose(w.sum(-1), 1.0, rtol=0, atol=1e-12)
    if np.any(w <= 0):
        raise ValueError("Invalid weights")

    def deviation(x):
        return np.sqrt(w) * (x - (x * w).sum(-1, keepdims=True))

    dn, dv = map(deviation, (n, v))
    x, y = [np.fft.rfft(a, norm="ortho") * np.sqrt(MULT) for a in (dn, dv)]
    signed = (x.conj() * y).real
    direct = (dn * dv).sum(-1)
    np.testing.assert_allclose(signed.sum(-1), direct, rtol=2e-12, atol=2e-12)
    if audit:
        kernel = np.exp(-2j * np.pi * np.arange(24)[:, None] * np.array([1.0, 2.0]) / 24) / np.sqrt(
            12
        )
        check = ((dn @ kernel).conj() * (dv @ kernel)).real
        np.testing.assert_allclose(check, signed[..., 1:3], rtol=2e-12, atol=2e-12)
    avg = signed.mean(0)
    levels = {
        "G": direct.mean(0),
        "low": avg[..., 1:3].sum(-1),
        "k1": avg[..., 1],
        "k2": avg[..., 2],
        "mid": avg[..., 3:6].sum(-1),
        "high": avg[..., 6:12].sum(-1),
        "ends": avg[..., 0] + avg[..., 12],
    }
    a, b = abs(x[..., 1:3]), abs(y[..., 1:3])
    N, V = [np.sqrt((u**2).mean(0)) for u in (a, b)]
    amp = (a * b).mean(0)
    if not np.all(np.isfinite(amp) & (amp > 0)):
        raise ValueError("Undefined low-mode phase")
    factors = np.stack([N, V, amp / (N * V), avg[..., 1:3] / amp], axis=-1)
    if not np.all(np.isfinite(factors)) or np.max(abs(factors[..., 2:])) > 1 + 1e-12:
        raise ValueError("Bad amplitude or correlation")
    np.testing.assert_allclose(factors.prod(-1), avg[..., 1:3], atol=1e-12)
    return levels, factors


def symmetric(a, b):
    """Average all replacement orders of five factors. Three nodes integrate degree four."""
    if a.shape != b.shape or a.shape[-1] != 5:
        raise ValueError("Expected five factors")
    grad = np.zeros_like(a, dtype=float)
    for node, weight in zip(
        (-np.sqrt(0.6), 0, np.sqrt(0.6)), (5 / 18, 8 / 18, 5 / 18), strict=True
    ):
        m = (a + b) / 2 + node * (a - b) / 2
        for k in range(5):
            grad[..., k] += weight * m[..., [j for j in range(5) if j != k]].prod(-1)
    return (a - b) * grad


def attribution(nt, pt, wnt=1.0, wpt=1.0):
    """Split each z,k separately. Inputs NT then PT; last two axes mode and factor."""

    def append(a, w):
        measure = np.broadcast_to(np.asarray(w)[..., None, None], a.shape[:-1] + (1,))
        return np.concatenate([a, measure], axis=-1)

    a, b = append(nt, wnt), append(pt, wpt)
    mean = (a + b) / 2
    delta = a - b
    ans = np.empty_like(mean)
    prev = np.ones(mean.shape[:-1])
    for k in range(4, -1, -1):
        ans[..., k] = delta[..., k] * prev * (a[..., :k].prod(-1) + b[..., :k].prod(-1)) / 2
        prev = prev * mean[..., k]
    alt = symmetric(a, b)
    for parts in (ans, alt):
        np.testing.assert_allclose(parts.sum(-1), a.prod(-1) - b.prod(-1), rtol=1e-11, atol=2e-11)
    return ans, alt


def transport(density, velocity, magnetic_flux):
    """Means over time and periodic y. 'density' can be a number or energy density."""
    mean = (density.mean(-1) * velocity.mean(-1)).mean(0)
    turb = ((density - density.mean(-1, keepdims=True)) * velocity).mean((0, -1))
    grad = magnetic_flux.mean((0, -1))
    total = (density * velocity + magnetic_flux).mean((0, -1))
    np.testing.assert_allclose(mean + turb + grad, total, rtol=1e-11, atol=1e-10)
    return {"turb": turb, "flow": mean, "gradB": grad, "total": total}


def channels(m, v, gb, core=None):
    """No division by density. Native E0 temperatures exist locally for the eight pilots only."""
    result = {}
    for j, (s, species, sign) in enumerate([("e", "elc", -1), ("i", "ion", 1)]):
        n = m[:, j] / 1e20
        perp = MASS[species] * m[:, j + 6] / 2
        kinetic = (MASS[species] * m[:, j + 4] / 2 + perp) / 1000
        mag = sign * perp / (EV * 1e20) * gb
        result["N" + s] = transport(n, v, mag)
        exb = transport(kinetic, v, np.zeros_like(v))
        result["K" + s] = {k: exb[k] for k in ("turb", "flow", "total")}
        if core is not None:
            np.testing.assert_array_equal(m[:, j], core[:, j])
            perp_temp = core[:, j + 6]
            energy = EV * core[:, j] * (core[:, j + 4] + 2 * perp_temp) / 2000
            result["nativeN" + s] = transport(n, v, n * sign * perp_temp * gb)
            result["F" + s] = transport(energy, v, energy * sign * perp_temp * gb)
    return result


def integrate(values, measure):
    return {k: float(np.sum(a * measure)) for k, a in values.items()}
