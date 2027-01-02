"""Continuous radial node 1. Electron load before the parallel mass solve, not voltage."""

import numpy as np

from gyrofluid import start
from gyrofluid.mixing import power, visible
from gyrofluid.projected.reference import BASIS
from gyrofluid.slope import resolve
from gyrofluid.spatial.score import ratio, require

THETA = 2 * np.pi * 11 / 24
SHIFT = np.exp(-1j * THETA)
NODES = np.arange(8)
EVEN = (0, 1, 3, 5)
H = visible.HATS
HX = H[NODES & 1][:, [1, 0]].T
HY = H[(NODES >> 1) & 1] @ np.array([1.0, SHIFT])
HZ = H[NODES >> 2]
SITES = [0, 1, 4, 5]
B = BASIS[np.ix_(EVEN, SITES)].T
TRANSFORM = np.block([[B, B], [B, -B]])


def assemble(values):
    z = np.zeros((17, *values.shape[2:]), complex)
    z[:-1] += values[:, 0]
    z[1:] += values[:, 1]
    return z


def deposit(geo, u):
    """The y+1 global node receives the source from the preceding cell."""
    return assemble(np.einsum("xzl...,xzl,xl,l,lb->zb...", u, geo[:2, ..., 0], HX, HY, HZ) / 8)


def projectors(geo):
    """First face, separately on each z Gauss layer, acting on y-even densities."""
    j = geo[:2, ..., 0]
    np.testing.assert_array_equal(j, j[..., NODES ^ 2])
    w = j[:, :, SITES].swapaxes(0, 1).reshape(16, 8)
    tests = np.zeros((2, 8))
    for i in range(2):
        tests[i, [2 * i, 2 * i + 1, 4 + 2 * i, 5 + 2 * i]] = visible.T.ravel()
    directions = tests[None] / w[:, None]
    projector = np.einsum(
        "zji,jk->zik", directions / (directions * tests).sum(2, keepdims=True), tests
    )
    return projector, w


def products(matrix):
    """Recover the integrated outer product <v node i × n_even node j>."""
    require(matrix.shape == (16, 2, 8, 2, 8), "mean-advection matrix")
    modal = np.empty((16, 8, 8), complex)
    multiplier = np.sqrt(3) * (1 - np.cos(THETA)) / start.STEP[1]
    for i in range(8):
        for j in range(8):
            v = i // 4
            density = j // 4
            odd = (2, 4, 6, 7)[(i % 4) ^ (j % 4)]
            modal[:, i, j] = matrix[:, v ^ density, odd, density, EVEN[j % 4]] / multiplier
    return (TRANSFORM @ modal @ TRANSFORM.T) / np.sqrt(2)


def binormal(weights, flux):
    # The y face cancels; only the weak volume against the continuous test remains.
    data = (weights * flux).reshape(16, 2, 4)
    return assemble(
        (SHIFT - 1)
        * np.einsum("zxl,xl,lb->zb", data, HX[:, SITES], HZ[SITES])
        / (4 * start.STEP[1])
    )


def advection(geo, mat):
    v = products(mat)
    p, w = projectors(geo)
    direct = binormal(w, np.einsum("zij,zij->zi", p, v))
    full = binormal(w, np.diagonal(v, axis1=1, axis2=2))
    return direct, full - direct


def origin(geo, mat, seed, phi):
    v = resolve.flow(geo, phi)
    np.testing.assert_allclose(v, v[..., NODES ^ 2], rtol=0.0, atol=1.0e-10)
    n = seed[:2] @ BASIS
    even = ((n + n[..., NODES ^ 2]) / 2)[:, :, SITES].swapaxes(0, 1).reshape(16, 8)
    speed = v[:, :, SITES].swapaxes(0, 1).reshape(16, 8)
    expected = speed[:, :, None] * even[:, None, :]
    np.testing.assert_allclose(products(mat), expected, rtol=1.0e-9, atol=1.0e-14)
    direct, rest = visible.split(geo, n)
    for pattern, actual in zip((direct, rest), advection(geo, mat), strict=True):
        flux = v * pattern
        rate = (
            np.where((NODES & 2) == 2, 1, -1)
            * np.sqrt(3)
            * (flux + flux[..., NODES ^ 2])
            / start.STEP[1]
        )
        np.testing.assert_allclose(deposit(geo, rate), actual, atol=1.0e-13, rtol=1.0e-9)


def partition(geo, poly, mat):
    # Preserve all terms; the six jump/face groups below are secondary checks.
    terms = deposit(geo, np.einsum("xzmk,ml->xzlk", poly, BASIS))
    d, r = advection(geo, mat)
    np.testing.assert_allclose(terms[:, 25] + terms[:, 49], d + r, rtol=1.0e-9, atol=1.0e-13)
    pieces = {k: terms[:, indices].sum(-1) for k, indices in power.GROUPS.items()}
    pieces["direct_input"] = d
    pieces["remaining_input"] = r
    pieces["total"] = terms[:, 59]
    np.testing.assert_allclose(
        sum(pieces[k] for k in power.GROUPS), pieces["total"], atol=1e-12, rtol=1.0e-9
    )
    scale = np.linalg.norm(terms[:, 59])
    for label, check in [
        ("radial_face", terms[:, 8:24]),
        ("binormal_face", terms[:, 24:32]),
        ("parallel_interior", terms[1:-1, 40:48]),
        ("wall", terms[:, 56]),
    ]:
        require(np.linalg.norm(check) < 1.0e-8 * scale + 1.0e-14, "uncancelled " + label)
    return pieces


def summarize(tag, terms, observed, tables):
    norm = np.linalg.norm(observed)
    np.testing.assert_allclose(terms["total"], observed, atol=1.0e-12, rtol=1.0e-9)
    for name, value in terms.items():
        projection = np.vdot(observed, value)
        tables["load"].append(
            tag
            | {
                "term": name,
                "size": ratio(np.linalg.norm(value), norm),
                "real": ratio(projection.real, norm**2),
                "imag": ratio(projection.imag, norm**2),
            }
        )


def measure(geo, seed, states, books, good, tables):
    partitions = {}
    for (arm, sub), end in states.items():
        if not good[arm, sub]:
            continue
        poly, mat = books[arm, sub][:2]
        terms = partition(geo, poly[1:].sum(0), mat[1:].sum(0))
        total = deposit(geo, (end[:2] - seed[:2]) @ BASIS)
        summarize({"scheme": arm, "sub": sub}, terms, total, tables)
        partitions[arm, sub] = terms
    for (arm, sub), values in partitions.items():
        if arm not in "XM" or ("P", sub) not in partitions:
            continue
        base = partitions["P", sub]
        change = {k: v - base[k] for k, v in values.items()}
        observed = deposit(geo, (states[arm, sub][:2] - states["P", sub][:2]) @ BASIS)
        summarize({"scheme": arm + "-P", "sub": sub}, change, observed, tables)
