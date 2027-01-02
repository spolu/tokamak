"""Post hoc sign checks on the two coefficients and first-interface jump penalty."""

import itertools

import numpy as np

from gyrofluid import start
from gyrofluid.flux import origin, pair
from gyrofluid.flux.score import rms
from gyrofluid.node import waves
from gyrofluid.projected import reference
from gyrofluid.slope import ledger, resolve
from gyrofluid.spatial.score import ratio, require

R = np.sqrt(3)
US = start.CS * 1.0e-6


def cross(tag, geo, sim, observed, tables):
    def parts(n, phi):
        u = pair.split(n[:2])
        v = resolve.flow(geo, phi)
        omega = (
            (v[0] - v[1]).mean(-1)
            * R
            * (1 - np.cos(2 * np.pi * 11 / 24))
            * US
            / (2 * start.STEP[1])
        )
        return u[0, :, 1], u[1, :, 4], omega

    options = [parts(*v) for v in (sim, observed)]
    for i, j, k in itertools.product((0, 1), repeat=3):
        a, b, w = options[i][0], options[j][1], options[k][2]
        correlation = np.conj(a) * b
        cos, coherence, deg = waves.alignment(a, b)
        power = np.vdot(a, a).real + np.vdot(b, b).real
        positions = 2 * w * correlation.real / power
        tables["crosses"].append(
            tag
            | {
                "native_x": i,
                "native_xy": j,
                "native_velocity": k,
                "cos": cos,
                "coherence": coherence,
                "angle_deg": deg,
                "quadrature": ratio(correlation.imag.sum(), np.linalg.norm(a) * np.linalg.norm(b)),
                "positive_z": int((positions > 0).sum()),
                "positive": positions[positions > 0].sum(),
                "negative": positions[positions < 0].sum(),
                "to_xy_us": positions.sum(),
            }
        )


def weighted(u, jac):
    return (u @ reference.BASIS * jac) @ reference.BASIS.T / 8


def identity(h, jac):
    w = pair.split(weighted(h, jac))
    size = np.linalg.norm(w)
    if not size:
        return None
    a = np.linalg.norm(w[0, :, 0])
    b = np.linalg.norm(w[0, :, 1] - R * w[1, :, 0])
    c = np.linalg.norm(w[1, :, 4])
    error = max(a, b, c) / size
    require(error < 1.0e-8, "first-face lift identity")
    return error


def power(left, right, h, jac):
    l = pair.split(left)
    dy = pair.split(h)
    s = pair.split(right) + l
    x = np.vdot(s[0, :, 1], dy[0, :, 1]).real
    d = np.vdot(s[1, :, 0], dy[1, :, 0]).real
    b = np.vdot(s[1, :, 4], dy[1, :, 4]).real
    den = np.vdot(l, l).real
    ab = np.vdot(l[0, :, 1], l[0, :, 1]).real + np.vdot(l[1, :, 4], l[1, :, 4]).real
    jden = np.vdot(left, weighted(left, jac)).real
    return {
        "x": x / den,
        "opposite_mean": d / den,
        "x_and_mean": (x + d) / den,
        "opposite_xy": b / den,
        "joint": ratio(x + b, ab),
        "all": np.vdot(s, dy).real / den,
        "weighted": np.vdot(left + right, weighted(h, jac)).real / jden,
        "identity": identity(h, jac),
    }


def integrated(tag, seed, geo, bins, tables):
    jac = geo[:2, ..., 0]
    now = seed[:2]
    for i, chunk in enumerate(bins[1:], 1):
        after = now + chunk[..., 59]
        for name, k in [("penalty", 13), ("electric", 8)]:
            tables["lift"].append(
                tag | {"bin": i, "term": name} | power(now, after, chunk[..., k], jac)
            )
        now = after


def penalty(geo, state, phi):
    """Lift mean-speed and fluctuating-speed pieces at the shared face."""
    n, m, e, p = np.moveaxis(state[0, :2, ..., :4], -1, 0)
    vel = m / n
    temp = 2 * (e - p) / n - vel**2
    require(temp.min() > 0 and n.min() > 0, "bad electron states")
    g = geo[:2, :, None]
    dx = start.STEP[0]
    ex = np.cross(g[..., 3:6], origin.gradient(phi[:2]))[..., 0]
    bound = (
        abs(ex)
        + abs(g[..., 6]) * (vel**2 + 6 * temp + 4 * abs(vel) * np.sqrt(temp))
        + 3.5 * abs(g[..., 9]) * p / n
    )
    speed = np.maximum(bound[..., ::2], bound[..., 1::2]).max(0)
    jump = origin.trace(n[0], 0, 1) - origin.trace(n[1], 0, -1)
    constant = speed.mean(1, keepdims=True)
    fluxes = (
        np.stack([speed, constant + 0 * speed, speed - constant], axis=-1) * jump[..., None] / dx
    )
    out = np.empty((*n.shape, 3))
    for i, side in enumerate((-1, 1)):
        out[0, ..., i::2, :] = -(1 + R * side) * fluxes / 2
        out[1, ..., i::2, :] = (1 - R * side) * fluxes / 2
    out /= g[..., 0, None]
    h = ledger.harmonic(reference.project(out)) * US
    np.testing.assert_allclose(h[..., 0], h[..., 1] + h[..., 2], atol=2.0e-13, rtol=1.0e-10)
    return h


def snapshot(tag, coeff, geo, state, phi, initial, tables):
    h = penalty(geo, state, phi)
    if initial is not None:
        np.testing.assert_allclose(h[..., 0], initial[..., 13] * US, atol=2.0e-12, rtol=1.0e-10)
    for k, term in enumerate(("actual", "mean_speed", "remainder")):
        stats = power(coeff[:2], coeff[:2], h[..., k], geo[:2, ..., 0])
        if term == "mean_speed":
            require(stats["weighted"] <= 1.0e-10, "mean speed drives total power")
        tables["penalty"].append(tag | {"term": term, "rms_us": rms(h[..., k])} | stats)
