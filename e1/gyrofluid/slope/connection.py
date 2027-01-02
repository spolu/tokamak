"""Static test: transport the upper potential trace by cellwise projection or node sampling."""

from itertools import pairwise

import numpy as np

from gyrofluid import start
from gyrofluid.flux import origin
from gyrofluid.flux.score import norm_error, rms
from gyrofluid.geometric import reference
from gyrofluid.node import waves
from gyrofluid.slope import jump, ledger
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import ratio, require
from gyrofluid.twist.reference import corners, shift

R = np.sqrt(3)
# Rows 1, x, y, xy. Columns x-,x+ at y-, then x-,x+ at y+.
BASIS = cases._basis()[[0, 1, 2, 4], :4]


def basis(x, y):
    a, b = R * (2 * x - 1), R * (2 * y - 1)
    return np.array([1.0, a, b, a * b])


def project(upper, lo, hi):
    """L2 project f(x,y+shift(x)) onto each receiver Q1 polynomial, shift linear in x.

    Shape: 24 y cells × 4 xy Gauss values. Split at every integer shift
    and every donor change. Integrate in y first: quadratic in y, then at
    most degree five in x, including the affine moving limit.
    """
    require(upper.shape == (24, 4) and np.isfinite(upper).all(), "upper trace")
    lower, greater = sorted((lo, hi))
    cuts = [0.0, 1.0]
    for i in range(int(np.floor(lower)) + 1, int(np.ceil(greater))):
        cuts.append((i - lo) / (hi - lo))
    cuts.sort()
    u = upper @ BASIS.T / 4
    out = np.zeros_like(u)
    xg, xw = np.polynomial.legendre.leggauss(3)
    for a, b in pairwise(cuts):
        for site, weight in zip(xg, xw, strict=True):
            x = (a + b + (b - a) * site) / 2
            delta = lo + x * (hi - lo)
            offset = int(np.floor(delta))
            edge = 1 - (delta - offset)
            for left, right, step in [(0.0, edge, offset), (edge, 1.0, offset + 1)]:
                for t in (-1 / R, 1 / R):
                    y = (left + right + t * (right - left)) / 2
                    local = y + delta - step
                    donor = np.roll(u, -step, axis=0) @ basis(x, local)
                    out += weight * (b - a) * (right - left) / 4 * np.outer(donor, basis(x, y))
    return out @ BASIS


def remapped(potential, method):
    """Change only the lower trace in the first two rings. Keep the opposite face fixed."""
    require(method in ("C", "N", "P"), "mapping")
    result = potential.copy()
    if method == "P":
        upper = origin.trace(potential[:2, -1], 2, 1)
        replace = np.stack([project(upper[x], shift(x), shift(x + 1)) for x in range(2)])
    else:
        raw = potential @ cases._basis().T / 8 @ cases._basis(7)
        replace = origin.trace(corners(raw, method)[:2, 0] @ reference.HATS, 2, -1)
    correction = replace - origin.trace(potential[:2, 0], 2, -1)
    for face, sign in [(slice(4), 1), (slice(4, None), -1)]:
        result[:2, 0, :, face] += correction * (1 + sign / R) / 2
    np.testing.assert_allclose(
        origin.trace(result[:2, 0], 2, 1),
        origin.trace(potential[:2, 0], 2, 1),
        atol=2e-14,
        rtol=0.0,
    )
    return result


def jumps(q):
    return np.roll(origin.trace(q, 1, -1), -1, axis=2) - origin.trace(q, 1, 1)


def local(geo, n, phi):
    v = (
        np.cross(geo[:2, :, None, :, 3:6], origin.gradient(phi[:2]))[..., 1]
        / geo[:2, :, None, :, 0]
    )
    v -= v.mean(2, keepdims=True)
    density = n[:2].mean(2, keepdims=True)
    flux = v * density
    even = v * (density + density[..., np.arange(8) ^ 2]) / 2
    delta = jumps(flux)
    rate = jump.SCALE * ledger.harmonic(delta) / jump.SYMBOL
    # The slope of a flux is determined by the two neighboring face jumps.
    lifted = R / 2 * (np.roll(delta, 1, axis=2) - delta) / start.STEP[1]
    np.testing.assert_allclose(ledger.harmonic(lifted), rate, atol=1.0e-10, rtol=0)
    return {
        "potential": jumps(phi[:2]) * start.T0,
        "velocity": jumps(v),
        "even_drive": jumps(even),
        "drive": delta,
    }, rate


def evaluate(frame, g, geo, n, ion, phi):
    """Use measured density throughout. No charge or flow from these tests enters an update."""
    raw = reference.real_corners(geo[..., 0], g, ion - n, free_ends=True)
    solved = raw @ reference.HATS
    truth, ref = local(geo, n, phi)
    measured = origin.trace(phi[:2, 0], 2, -1)
    measured_k = ledger.harmonic(measured[:, None])[:, 0]
    for base, potential in [("packet", phi), ("charge", solved)]:
        for method in ("observed", "C", "N", "P") if base == "packet" else ("C", "N", "P"):
            tag = {"frame": frame, "source": base, "mapping": method}
            trial = phi if method == "observed" else remapped(potential, method)
            fields, rate = local(geo, n, trial)
            face = origin.trace(trial[:2, 0], 2, -1)
            mode = ledger.harmonic(face[:, None])[:, 0]
            wrap = abs(fields["potential"][:, :, -1]).max()
            fluct = lambda u: u - u.mean(1, keepdims=True)
            yield (
                "mapping",
                tag
                | {
                    "lower_rel": norm_error(fluct(face), fluct(measured)),
                    "lower_k11_rel": norm_error(mode, measured_k),
                    "lower_k11_cos": waves.alignment(mode, measured_k)[0],
                    "largest_jump_v": abs(fields["potential"]).max(),
                    "periodic_jump_v": wrap,
                    "jump_k11_rel": norm_error(
                        ledger.harmonic(fields["potential"]), ledger.harmonic(truth["potential"])
                    ),
                    "jump_k11_cos": waves.alignment(
                        ledger.harmonic(fields["potential"]), ledger.harmonic(truth["potential"])
                    )[0],
                    "drive_rms_us": rms(rate) * start.CS * 1e-6,
                    "drive_rel": norm_error(rate, ref),
                    "drive_cos": waves.alignment(rate, ref)[0],
                    "drive_lower_share": ratio(
                        np.linalg.norm(rate[:, 0]) ** 2, np.linalg.norm(rate) ** 2
                    ),
                },
            )
            for key, field in fields.items():
                k11 = ledger.harmonic(field)
                for x in (0, 1):
                    for part, sl in [
                        ("lower", slice(1)),
                        ("middle", slice(1, -1)),
                        ("upper", slice(-1, None)),
                    ]:
                        yield (
                            "seams",
                            tag
                            | {
                                "x": x,
                                "part": part,
                                "quantity": key,
                                "raw_max": abs(field[x, sl]).max(),
                                "raw_rms": rms(field[x, sl]),
                                "wrap_max": abs(field[x, sl, -1]).max(),
                                "mode_rms": rms(k11[x, sl]),
                            },
                        )
