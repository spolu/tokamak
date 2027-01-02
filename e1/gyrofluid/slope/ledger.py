"""Read the k11 ledger. Reconstruct the origin independently in physical space."""

import re

import numpy as np

from gyrofluid import inputs, start
from gyrofluid.flux import budget, origin
from gyrofluid.geometric import chart
from gyrofluid.slope import run
from gyrofluid.spatial.score import require
from gyrofluid.twist.reference import shift

LABELS = (
    budget.LABELS[:48]
    + [("y_volume", t) for t in budget.TERMS]
    + [("wall", "loss"), ("external", "source"), ("slope", "transfer"), ("rhs", "total")]
)
SHAPE = (11, 2, 16, 5, 60)
LOW = np.array([0, 1, 4, 5])


def harmonic(a):
    """x,z,y,site,... → x,z,site,... with the cell-index phase convention."""
    return np.sqrt(2) * np.fft.rfft(a - a[:, :, 0:1], axis=2, norm="forward")[:, :, 11]


def tests(v):
    return np.concatenate(
        [v.mean(3, keepdims=True), 0.5 * (v[:, :, :, LOW + 2] - v[:, :, :, LOW])], axis=3
    )


def check(a, scheme):
    require(a.shape == SHAPE and np.isfinite(a).all(), "slope layout")
    require(
        not a[..., 0, 58].any() and not a[:, 0, :, :, 16:24].any() and not a[:, 1, :, :, 56].any(),
        "slope mask",
    )
    np.testing.assert_allclose(a[..., :59].sum(-1), a[..., 59], atol=2.0e-11, rtol=1.0e-10)
    expected = -0.1 * np.take(a[..., 1:, :], run.CUTS[scheme], axis=-1).sum(-1)
    np.testing.assert_allclose(a[..., 1:, 58], expected, atol=2.0e-12, rtol=1.0e-10)
    np.testing.assert_allclose(a[..., 0, 48:56], 0, atol=2.0e-13)
    require(not a[..., 57].any(), "nonzonal external source")


def load(path, scheme, steps, accepted, pending):
    inputs.guard(path)
    (r,) = re.findall(
        r"^SLOPE (\d+) (\d+) (\S+) (\S+) (\S+)$", (path / "run.log").read_text(), re.MULTILINE
    )
    require(tuple(map(int, r[:2])) == (accepted, pending), "slope step count")
    work, closure, mean = map(float, r[2:])
    require(
        0 <= work < 1.0e-9 and 0 <= closure < 2.0e-11 and 0 <= mean < 1.0e-12, "slope consistency"
    )
    v = np.fromfile(path / "slope.f64", "<c16").reshape(SHAPE)
    require(not v[1 + (10 * accepted + steps - 1) // steps :].any(), "unaccepted bin")
    check(v, scheme)
    return v, {"work": work, "nodal": closure, "mean_change": mean, "pending": pending}


def faces(k):
    """Vector of (left, right, overlap) for each interior connection."""
    x, z, y = np.indices((2, 16, 24)).reshape(3, -1)
    ids = np.arange(len(x))
    if k == 0:
        return ids, ids + 16 * 24, np.ones(len(ids))
    if k == 1:
        return ids, np.roll(ids.reshape(-1, 24), -1, axis=-1).ravel(), np.ones(len(ids))
    plain = z != 15
    u = y[~plain] - shift(x[~plain] + 0.5)
    lower = np.floor(u).astype(int)
    frac = u - lower
    base = x[~plain] * 16 * 24
    return (
        np.r_[ids[plain], ids[~plain], ids[~plain]],
        np.r_[ids[plain] + 24, base + lower % 24, base + (lower + 1) % 24],
        np.r_[np.ones(plain.sum()), 1 - frac, frac],
    )


def reference(g, packet, phi, *, project=tests):
    """Direct weak forms using tensor traces, full face collection and y FFT."""
    geo = chart.nodal(g)[:3, :, None]
    jac = geo[..., 0]
    n, m, e, p = np.moveaxis(packet[0, :3, ..., :4], -1, 0)
    vel = m / n
    temp = 2 * (e - p) / n - vel**2
    ex = np.cross(geo[..., 3:6], origin.gradient(phi[:3]))
    rates = np.zeros((3, 16, 24, 8, 60))
    for k, h in enumerate(start.STEP):
        a = ex[..., k]
        c = geo[..., 6 + k]
        b = geo[..., 9 + k]
        streaming = geo[..., 2] / np.sqrt(start.MU) if k == 2 else 0.0
        alpha = (
            abs(a)
            + abs(streaming) * (abs(vel) + 2.3344142183389773 * np.sqrt(temp))
            + abs(c) * (vel**2 + 6 * temp + 4 * abs(vel) * np.sqrt(temp))
            + abs(b) * 3.5 * p / n
        )
        lo = np.flatnonzero((np.arange(8) & (1 << k)) == 0)
        hi = lo + (1 << k)
        flow = a.mean(2, keepdims=True)
        density = n.mean(2, keepdims=True)
        contributions = (
            (a - flow) * density,
            flow * n,
            (a - flow) * (n - density),
            streaming * m,
            -2 * c * (e - p) - b * p,
        )
        left, right, fraction = faces(k)
        speed = np.maximum(alpha[..., lo], alpha[..., hi]).reshape(-1, 4)
        bound = np.maximum(speed[left], speed[right])
        for j, q in enumerate((*contributions, n)):
            if j < 5:
                slot = (0, 48, 32)[k] + j
                volume = (q[..., hi] + q[..., lo]) * np.sqrt(3) / h
                rates[..., hi, slot] += volume
                rates[..., lo, slot] -= volume
            plus = origin.trace(q, k, 1).reshape(-1, 4)[left]
            minus = origin.trace(q, k, -1).reshape(-1, 4)[right]
            face = (plus + minus if j < 5 else bound * (plus - minus)) * fraction[:, None] / h
            # Accumulate separately for each side before applying test functions.
            for index, side in ((left, 1), (right, -1)):
                totals = np.zeros((3 * 16 * 24, 4))
                np.add.at(totals, index, face)
                lift = totals.reshape(3, 16, 24, 4)
                for sites, sign in ((lo, -1), (hi, 1)):
                    force = lift * (-side - sign * np.sqrt(3)) / 2
                    if k == 0:
                        for x in (0, 1):
                            cell = x + int(side < 0)
                            rates[cell, ..., sites, 8 + 8 * x + j] += np.moveaxis(
                                force[cell], -1, 0
                            )
                    else:
                        rates[..., sites, (24 if k == 1 else 40) + j] += force
    edge = 2 * np.maximum(geo[0, ..., 6], 0) * (e[0] - p[0]) + np.maximum(geo[0, ..., 9], 0) * p[0]
    for site in (0, 2, 4, 6):
        for parity in (0, 1):
            rates[0, :, :, site + parity, 56] = (
                -edge[..., site] * (1 + (1 - 2 * parity) * np.sqrt(3)) / start.STEP[0]
            )
    rates /= jac[..., None]
    return harmonic(project(rates[:2]))[..., :58]


def symbol(even, odd):
    """Central y term in the slope equation, not the cell-mean equation."""
    theta = 2 * np.pi * 11 / 24
    return (np.sqrt(3) * (1 - np.cos(theta)) * even + 3j * np.sin(theta) * odd) / start.STEP[1]


def initial(g, packet, phi):
    expected = reference(g, packet, phi)
    geo = chart.nodal(g)[:2, :, None]
    a = np.cross(geo[..., 3:6], origin.gradient(phi[:2]))[..., 1] / geo[..., 0]
    n = packet[0, :2, ..., 0]
    v = a.mean(2, keepdims=True)
    errors = []
    for j, f in enumerate(((a - v) * n.mean(2, keepdims=True), v * n)):
        m = harmonic(f)
        prediction = symbol(
            0.5 * (m[..., LOW + 2] + m[..., LOW]), 0.5 * (m[..., LOW + 2] - m[..., LOW])
        )
        actual = expected[:, :, 1:, 24 + j] + expected[:, :, 1:, 48 + j]
        errors.append(abs(prediction - actual).max())
    require(max(errors) < 1.0e-10, "slope symbol")
    return expected, max(errors)
