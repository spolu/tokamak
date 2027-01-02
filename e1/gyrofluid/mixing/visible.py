"""A radial jump flux lies in a discrete null space of the electrostatic source."""

import numpy as np

from gyrofluid.mixing.power import norm2
from gyrofluid.projected.reference import BASIS
from gyrofluid.spatial.score import ratio, require

ROOT = np.sqrt(3)
NEAR = (1 + ROOT) / 2
FAR = 1 - NEAR
T = np.array([[FAR, NEAR], [-NEAR, -FAR]])[:, None, None, :]
HATS = np.array([[NEAR / ROOT, -FAR / ROOT], [-FAR / ROOT, NEAR / ROOT]])


def split(geo, u):
    """Project one complex harmonic, input and outputs in Gauss coordinates."""
    weights = geo[:2, ..., 0].reshape(2, 16, 4, 2)
    require(
        u.shape == (2, 16, 8) and np.isfinite(u).all() and (weights > 0).all(), "face projection"
    )
    directions = T / weights
    jump = (T * u.reshape(weights.shape)).sum((0, 3))
    amplitude = jump / (T * directions).sum((0, 3))
    direct = (directions * amplitude[None, :, :, None]).reshape(u.shape)
    return direct, u - direct


def deposition(geo, u):
    """Radial hat loads before assembly in y,z, sufficient to prove cancellation."""
    weighted = (u * geo[:2, ..., 0]).reshape(2, 16, 4, 2)
    load = weighted @ HATS / 2
    return np.stack((load[0, ..., 0], load[0, ..., 1] + load[1, ..., 0], load[1, ..., 1])), load


def check(geo, u):
    direct, rest = split(geo, u)
    jac = geo[:2, ..., 0]
    full = norm2(np.sqrt(jac) * u)
    projected = norm2(np.sqrt(jac) * direct)
    remainder = norm2(np.sqrt(jac) * rest)
    assembled, sides = deposition(geo, direct)
    null = ratio(np.linalg.norm(assembled), np.linalg.norm(sides))
    orthogonality = ratio(abs(np.vdot(jac * direct, rest)), full)
    trace = ratio(np.linalg.norm((rest.reshape(2, 16, 4, 2) * T).sum((0, 3))), np.linalg.norm(u))
    require(
        all(v is None or v < 1.0e-12 for v in (null, orthogonality, trace)),
        "radial load projection",
    )
    np.testing.assert_allclose(projected + remainder, full, atol=0.0, rtol=3.0e-13)
    return {
        "direct_fraction": ratio(projected, full),
        "residual_fraction": ratio(remainder, full),
        "load_residual": null,
        "orthogonality": orthogonality,
        "trace_residual": trace,
    }


def item(tag, geo, name, value, ref, tables):
    stats = check(geo, value)
    jac = geo[:2, ..., 0]
    rel = ratio(np.linalg.norm(np.sqrt(jac) * value), np.linalg.norm(np.sqrt(jac) * ref))
    best = ratio(
        np.linalg.norm(np.sqrt(jac) * split(geo, value)[1]), np.linalg.norm(np.sqrt(jac) * ref)
    )
    tables["subspace"].append(tag | {"vector": name, "rel": rel, "residual_rel": best} | stats)


def trajectory(geo, initial, reference, states, books, good, tables):
    """Two-ring Gauss spectra, with charge and density never interchanged."""
    for key in ("density", "charge"):
        tag = {"quantity": key, "scheme": "kinetic", "sub": 0}
        seed = initial[key]
        truth = reference[key]
        for name, value in [("start", seed), ("endpoint", truth), ("increment", truth - seed)]:
            item(tag, geo, name, value, truth, tables)
        for (arm, sub), values in states.items():
            if not good[arm, sub]:
                continue
            tag = {"quantity": key, "scheme": arm, "sub": sub}
            end = values[key]
            for name, value in [
                ("endpoint", end),
                ("increment", end - seed),
                ("error", end - truth),
            ]:
                item(tag, geo, name, value, truth, tables)
            if arm in "XM" and good.get(("P", sub)):
                item(tag, geo, "change_vs_P", end - states["P", sub][key], truth, tables)
    for (arm, sub), book in books.items():
        if not good.get((arm, sub)):
            continue
        for i, b in enumerate(book[0]):
            for name, k in [("first_jump", 13), ("electric_drive", 8)]:
                v = b[..., k] @ BASIS
                stat = check(geo, v)
                actual, sides = deposition(geo, v)
                error = ratio(np.linalg.norm(actual), np.linalg.norm(sides))
                require(
                    error is not None and error < 1.0e-8 and stat["residual_fraction"] < 1.0e-14,
                    "not a first-face transfer",
                )
                tables["null"].append(
                    {
                        "scheme": arm,
                        "sub": sub,
                        "bin": i,
                        "term": name,
                        "residual": error,
                        "rest_power": stat["residual_fraction"],
                    }
                )
