"""Independent physical-space reconstruction and checks on accepted-stage integrals."""

import re

import numpy as np

from gyrofluid import inputs, start
from gyrofluid.flux import origin, pair
from gyrofluid.geometric import chart
from gyrofluid.mixing import run
from gyrofluid.projected import penalty, reference, score
from gyrofluid.slope import resolve
from gyrofluid.spatial.score import require

NAMES = ("local", "uniform", "background", "maximum", "actual")
FACES = (11, 16, 4, 5)
ACTIONS = (11, 5, 4)
POWERS = (11, 181)


def products(arm, speed, jump):
    run.field(arm)
    require(
        speed.shape == jump.shape == (16, 24, 4)
        and np.isfinite(jump).all()
        and np.isfinite(speed).all()
        and (speed >= 0).all(),
        "bad jump",
    )
    zone = speed.mean(1, keepdims=True)
    mean = jump.mean(1, keepdims=True)
    baseline = speed * jump
    maximum = speed.max(1, keepdims=True) * jump
    no_mix = speed * (jump - mean) + zone * mean
    actual = {"M": maximum, "X": no_mix}.get(arm, baseline)
    return np.stack((baseline, zone * jump, (speed - zone) * mean, maximum, actual), axis=-1)


def lift(geo, flux):
    """One common face, right trace of x0 and left trace of x1. Return modal rates."""
    jac = geo[:2, ..., 0]
    h = np.empty((2, 16, 8), complex)
    for i, side in enumerate((-1, 1)):
        h[0, :, i::2] = -(1 + np.sqrt(3) * side) * flux / 2
        h[1, :, i::2] = (1 - np.sqrt(3) * side) * flux / 2
    return (h / jac) @ reference.BASIS.T / (8 * start.STEP[0])


def observe(arm, geo, state, phi):
    speed = penalty.speeds(geo, state, phi)[0]
    n = state[0, :2, ..., 0]
    jump = origin.trace(n[0], 0, 1) - origin.trace(n[1], 0, -1)
    face = products(arm, speed, jump)
    wave = penalty.spectrum(jump - jump[:, :1])[:, 11]
    modes = penalty.spectrum(face - face[:, :1])[:, 11]
    centered = jump - jump.mean(1, keepdims=True)
    actions = (-2 / start.STEP[0]) * np.stack(
        [
            (wave.conj()[..., None] * modes).real.sum((0, 1)),
            (jump.mean(1)[..., None] * face.mean(1)).sum((0, 1)),
            (jump[..., None] * face).sum((0, 1, 2)) / 24,
            (centered[..., None] * (face - face.mean(1, keepdims=True))).sum((0, 1, 2)) / 24,
        ],
        axis=1,
    )
    return modes, actions


def radius(geo, state, phi):
    """Spectral radius of frozen radial flux Jacobian at each positive Gauss site.

    Use the orthonormal tangent basis 1, ξ, (ξ²−1)/√2, W−1 (standard normal ξ,
    unit exponential W). This is not a bound for the self-consistent field solve.
    """
    n, m, e, p = np.moveaxis(state[0, :2, ..., :4], -1, 0)
    u = m / n
    t = 2 * (e - p) / n - u**2
    require((n > 0).all() and (t > 0).all() and (p > 0).all(), "bad characteristic state")
    g = geo[:2, :, None]
    a = np.cross(g[..., 3:6], origin.gradient(phi[:2]))[..., 0]
    c, b = -g[..., 6], -g[..., 9]
    r = np.sqrt(2.0)
    xi = np.array([[0, 1, 0, 0], [1, 0, r, 0], [0, r, 0, 0], [0, 0, 0, 0]])
    square = np.array([[1, 0, r, 0], [0, 3, 0, 0], [r, 0, 5, 0], [0, 0, 0, 1]])
    perp = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 3]])
    matrix = (
        (a + c * u * u)[..., None, None] * np.eye(4)
        + (2 * c * u * np.sqrt(t))[..., None, None] * xi
        + (c * t)[..., None, None] * square
        + (b * p / n)[..., None, None] * perp
    )
    return abs(np.linalg.eigvalsh(matrix)).max(-1)


def derivative(geo, seed, terms, phi):
    n = seed[:2] @ reference.BASIS
    lifts = np.einsum("xzmk,ml->xzlk", terms, reference.BASIS)
    jpower = 2 * ((geo[:2, ..., 0] * n.conj())[..., None] * lifts).real.sum((0, 1, 2))
    a, b = score.vectors(seed)["joint"]
    h = pair.split(terms)
    ap = 2 * (a.conj()[:, None] * h[0, :, 1]).real.sum(0)
    bp = 2 * (b.conj()[:, None] * h[1, :, 4]).real.sum(0)
    v = resolve.flow(geo, phi)
    omega = (
        (v[0] - v[1]).mean(-1)
        * np.sqrt(3)
        * (1 - np.cos(2 * np.pi * 11 / 24))
        / (2 * start.STEP[1])
    )
    return np.r_[jpower, ap, bp, 2 * (omega * a.conj() * b).real.sum()]


def check(arm, geo, poly, flux, act, power):
    require(
        flux.shape == FACES
        and act.shape == ACTIONS
        and power.shape == POWERS
        and all(np.isfinite(v).all() for v in (flux, act, power)),
        "mixing layout",
    )
    for a in (flux, act.swapaxes(1, 2)):
        target = {"X": a[..., 0] - a[..., 2], "M": a[..., 3]}.get(arm, a[..., 0])
        np.testing.assert_allclose(a[..., 4], target, atol=2.0e-13, rtol=1.0e-10)
    np.testing.assert_allclose(
        act[:, :, 1] + act[:, :, 3], act[:, :, 2], atol=2.0e-12, rtol=1.0e-11
    )
    require(
        (act[:, [0, 1, 3, 4], 2] <= 1.0e-14).all() and (act[:, [1, 3], 0] <= 1.0e-14).all(),
        "positive total or uniform mode action",
    )
    if arm in ("X", "M"):
        require((act[:, 4, 3] <= 1.0e-14).all(), "nonzero power source")
    for i in range(11):
        np.testing.assert_allclose(
            lift(geo, flux[i, ..., 4]), poly[i, ..., 13], rtol=2.0e-9, atol=2.0e-12
        )
    group = power[:, :180].reshape(11, 3, 60)
    np.testing.assert_allclose(group[:, :, :59].sum(-1), group[:, :, 59], rtol=2.0e-9, atol=1.0e-14)
    np.testing.assert_allclose(power[:, 13], act[:, 4, 0], atol=1.0e-16, rtol=2.0e-9)


def load(folder, arm, sub, it, pending, g, packet, phi):
    inputs.guard(folder)
    run.field(arm)
    (r,) = re.findall(
        r"^MIX (\d+) (\d+) (\d+) (\d+) (\d+) (\S+) (\S+) (\S+)$",
        (folder / "run.log").read_text(),
        re.MULTILINE,
    )
    calls, steps, sites, opposing, weaker = map(int, r[:5])
    excess, mean, bound = map(float, r[5:])
    require(
        steps == it
        and calls == 3 * it + pending
        and sites == calls * 16 * 24 * 4
        and 0 <= opposing <= weaker <= sites
        and (arm == "X" or not weaker)
        and 0 <= excess < 1.0e-12
        and 0 <= mean < 1.0e-12
        and bound == 1.0,
        "stage diagnostics",
    )
    geo = chart.nodal(g)
    modes, actions = observe(arm, geo, packet, phi)
    poly, mat, stats = reference.load(
        folder, sub, it, pending, g, packet, phi, first_jump=lift(geo, modes[..., 4])
    )
    flux = np.fromfile(folder / "mix.f64", "<c16").reshape(FACES)
    act = np.fromfile(folder / "action.f64", "<f8").reshape(ACTIONS)
    power = np.fromfile(folder / "powers.f64", "<f8").reshape(POWERS)
    require(
        not any(a[1 + (10 * it + sub - 1) // sub :].any() for a in (flux, act, power)),
        "unaccepted mixing bin",
    )
    check(arm, geo, poly, flux, act, power)
    np.testing.assert_allclose(flux[0], modes, atol=1e-14, rtol=1.0e-10)
    np.testing.assert_allclose(act[0], actions, atol=1e-14, rtol=1.0e-10)
    seed = score.polynomial(packet[0, ..., 0])
    raw = derivative(geo, seed, poly[0], phi)
    np.testing.assert_allclose(power[0], raw, atol=2.0e-17, rtol=1.0e-9)
    return (
        poly,
        mat,
        flux,
        act,
        power,
        stats
        | {
            "calls": calls,
            "sites": sites,
            "opposing": opposing,
            "weaker": weaker,
            "excess": excess,
            "zone_error": mean,
            "bound": bound,
            "flux_error": abs(flux[0] - modes).max(),
            "power_error": abs(power[0] - raw).max(),
        },
    )
