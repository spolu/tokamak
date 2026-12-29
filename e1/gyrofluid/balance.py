"""Gyrocentre number and magnetic-moment balances on T,X,Y,Z cell means (SI)."""

import numpy as np
from e0.physics import EV, MASS

DT = 2e-6


def avg(f):
    return f.mean(axis=-2, keepdims=True)


def fluct(f):
    return f - avg(f)


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


class Chart:
    """Centered derivatives. Only interior x,z scores. y wraps; no parallel wrap."""

    def __init__(self, geo, order):
        if order not in (2, 4):
            raise ValueError("Bad gradient order")
        self.order = order
        self.step = []
        for axis, n, length in zip("xyz", (36, 24, 16), (0.12, 0.18426927174562848, 2 * np.pi)):
            h = length / n
            np.testing.assert_allclose(np.diff(geo[axis]), np.full(n, h), atol=1e-10, rtol=0)
            self.step.append(h)
        self.j = geo["jacobgeo"]
        self.b = geo["bmag"]
        self.unit = geo["b_i"]
        if not (np.all(self.j > 0) and np.all(self.b > 0) and np.all(self.unit[2] > 0)):
            raise ValueError("Invalid geometry")
        # Covariant b_i, with b^z = 1/b_z since this chart is field aligned.
        self.parallel = self.j / self.unit[2]
        bx, by, bz = map(self.grad, self.unit)
        self.curl = (bz[1] - by[2], bx[2] - bz[0], by[0] - bx[1])  # J curl b
        self.gb = self.grad(self.b)
        self.bcross = cross(self.unit, self.gb)
        self.curl_b = dot(self.curl, self.gb)
        self.curl_over_b = tuple(
            c / self.b + d / self.b**2 for c, d in zip(self.curl, self.bcross, strict=True)
        )

    def diff(self, f, i):
        axis, h = i - 3, self.step[i]
        if i == 1:
            d = (np.roll(f, -1, axis) - np.roll(f, 1, axis)) / (2 * h)
            if self.order == 4:
                d = 4 * d / 3 - (np.roll(f, -2, axis) - np.roll(f, 2, axis)) / (12 * h)
            return d
        d = np.gradient(f, h, axis=axis, edge_order=2)
        if self.order == 4:
            a = np.moveaxis(f, axis, 0)
            out = np.moveaxis(d, axis, 0)
            out[2:-2] = 4 * out[2:-2] / 3 - (a[4:] - a[:-4]) / (12 * h)
        return d

    def grad(self, f):
        return tuple(self.diff(f, i) for i in range(3))

    def electric(self, phi):
        dphi = self.grad(phi)
        # v_E^i and div v_E = grad(phi) . curl(b/B).
        vel = tuple(c / (self.j * self.b) for c in cross(self.unit, dphi))
        return vel, dot(self.curl_over_b, dphi) / self.j

    def stream(self, flux):
        return -self.diff(self.parallel * flux, 2) / self.j

    def rates(self, state, stream, parallel, perp, sign, electric):
        """Expanded -div(flux). parallel and perp in density × eV × weight units."""
        vel, div = electric
        # div(curl b)=0. div(b × grad B) = grad B . curl b.
        c = dot(self.curl, self.grad(parallel / self.b))
        g = (dot(self.bcross, self.grad(perp)) + perp * self.curl_b) / self.b**2
        return {
            "E": -dot(vel, self.grad(state)) - state * div,
            "S": self.stream(stream),
            "C": -sign * c / self.j,
            "G": -sign * g / self.j,
        }


def hilbert(temp):
    """-i sign(k_parallel) in z. Twist inside, even extension at open ends.

    The lower ghost draws from upper y + s*Ly, so f_m(z+2π)=e^(-2πims) f_m(z).
    Keep the real part at the self-conjugate binormal Nyquist mode.
    """
    nx, ny, nz = temp.shape[-3:]
    if (nx, ny, nz) != (36, 24, 16):
        raise ValueError("Expected the Miller scan grid")
    a = (
        0.8727315068
        - np.sqrt(0.8727315068 * (0.8727315068 - 0.4 * (1.0968432365089495 - 0.8727315068)))
    ) / 0.2
    r = a + (np.arange(12) + 0.5) / 300 - 0.04
    q = 1.2 + 1.4 * (r / a) ** 2
    twist = (1.5 * q)[:, None, None] * np.arange(ny // 2 + 1)[:, None]
    shift = twist - np.rint(twist)
    unwind = np.exp(2j * np.pi * shift * np.arange(nz) / nz)
    closed = np.fft.rfft(temp[..., :12, :, :], axis=-2)
    k = (np.fft.fftfreq(nz) * nz - shift + nz / 2) % nz - nz / 2
    mult = np.where(abs(k) == nz / 2, 0, -1j * np.sign(k))
    field = np.fft.ifft(np.fft.fft(closed * unwind) * mult) * unwind.conj()
    result = np.empty_like(temp)
    result[..., :12, :, :] = np.fft.irfft(field, n=ny, axis=-2)
    opened = temp[..., 12:, :, :]
    even = np.concatenate((opened, opened[..., ::-1]), axis=-1)
    result[..., 12:, :, :] = np.fft.irfft(-1j * np.fft.rfft(even), n=2 * nz)[..., :nz]
    return result


def species(fields, chart, s, electric, measured=None):
    """Generate prognostic quantities and terms; no fitted quantities or labels in the RHS."""
    mass = MASS[("elc", "ion")[s]]
    sign = (-1, 1)[s]
    n, m1, par, perp = fields[:, s:8:2].transpose(1, 0, 2, 3, 4)
    par = par * (mass / EV)
    perp = perp * (mass / (2 * EV))
    yield "n", n, chart.rates(n, m1, par, perp, sign, electric)

    # Linearize products and division around instantaneous y means at each x,z.
    # Fluctuations include every cell. Not a density floor or an inferred DG division.
    n0 = avg(n)
    # Each stencil differentiates along x OR z. An x,z corner outside both
    # interior strips cannot reach a score. Keep signed arithmetic there.
    if np.any(n0 == 0) or np.any(n0[:, 2:-2] <= 0) or np.any(n0[..., 2:-2] <= 0):
        raise ValueError("Invalid denominator in the ring expansion")
    t0 = avg(perp) / n0
    u0 = avg(m1) / n0
    dt = (perp - t0 * n) / n0
    k = t0 * par + avg(par) * dt
    g = 2 * t0 * (perp + n0 * dt)
    flow = t0 * m1 + u0 * n0 * dt
    b = chart.b
    state = perp / b
    terms = chart.rates(state, flow / b, k / b, g / b, sign, electric)
    speed = np.sqrt(2 * 100 * EV / (np.pi * mass))
    # Local heat conduction, field-line quadrature, and a relative-flow control.
    # T~ in eV; the reference length in the gradient basis is 1 m.
    other = 1 - s
    current = t0 * (m1 - fields[:, 2 + other])
    flux = {
        "D": -n0 * speed * chart.diff(dt, 2) / chart.unit[2],
        "H": n0 * speed * hilbert(dt),
        "J": current,
    }
    if measured is not None:
        raw = measured[:, 2 * s + 1] * (1e30 * mass / (2 * EV))
        flux["M3"] = raw - flow
    for name, value in flux.items():
        terms[name] = chart.stream(value / b)
    yield "mu", state, terms
    if measured is not None:
        yield "heat", flux.pop("M3"), flux
