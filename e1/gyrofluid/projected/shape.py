"""Symmetric finite differences of the two-cell facing fraction."""

import numpy as np

from gyrofluid.flux import pair
from gyrofluid.flux.score import norm_error, rms
from gyrofluid.node import waves
from gyrofluid.spatial.score import ratio, require

R = np.sqrt(3)


def fraction(a, b):
    v = a + R * np.array([[1], [-1]]) * b
    den = 2 * (np.vdot(a, a).real + 3 * np.vdot(b, b).real)
    require(den > 0, "unresolved trace")
    return np.vdot(v, v).real / den, den, v


def weights(a, b, c, d):
    """Return the two linear forms that sum to the exact fraction change."""
    left, dl, vl = fraction(a, b)
    right, dr, vr = fraction(c, d)
    h = (dl + dr) / 2
    x = (vl + vr - (left + right) * (a + c)) / h
    y = (R * np.array([[1], [-1]]) * (vl + vr) - 3 * (left + right) * (b + d)) / h
    close = np.vdot(x, c - a).real + np.vdot(y, d - b).real
    np.testing.assert_allclose(close, right - left, atol=2.0e-14, rtol=0.0)
    return x, y


def allocate(tag, seed, bins, groups, tables):
    for key, i, j, ch in [("even", 0, 1, 1), ("odd", 2, 4, 0)]:
        start = seed[:2, :, [i, j]]
        tag0 = tag | {"parity": key}
        changes = bins[1:, :, :, [i, j], :]
        steps = np.concatenate([start[None], start + np.cumsum(changes[..., 59], 0)])
        for tick, step in enumerate(steps):
            v = pair.split(step)
            a = v[ch, :, 0]
            b = R * v[1 - ch, :, 1]
            c, h, angle = waves.alignment(a, b)
            tables["shape"].append(
                tag0
                | {
                    "tick": tick,
                    "facing": fraction(step[..., 0], step[..., 1])[0],
                    "ratio": ratio(rms(b), rms(a)),
                    "mismatch": norm_error(b, a),
                    "cos": c,
                    "coherence": h,
                    "angle_deg": angle,
                }
            )
        for blocks in (1, 2, 5, 10):
            totals = np.zeros((len(groups), 2))
            width = 10 // blocks
            for low in range(0, 10, width):
                high = low + width
                a, b = steps[low].transpose(2, 0, 1)
                c, d = steps[high].transpose(2, 0, 1)
                x, y = weights(a, b, c, d)
                raw = changes[low:high].sum(0)
                values = np.empty_like(totals)
                for n, (name, indices) in enumerate(groups.items()):
                    rate = np.take(raw, indices, axis=-1).sum(-1)
                    values[n] = np.vdot(x, rate[..., 0]).real, np.vdot(y, rate[..., 1]).real
                    if blocks == 10:
                        tables["bins"].append(
                            tag0
                            | {
                                "bin": high,
                                "process": name,
                                "base": values[n, 0],
                                "tilt": values[n, 1],
                                "sum": values[n].sum(),
                            }
                        )
                np.testing.assert_allclose(
                    values.sum(), fraction(c, d)[0] - fraction(a, b)[0], atol=1.0e-8, rtol=0.0
                )
                totals += values
            for name, (u, v) in zip(groups, totals, strict=True):
                tables["allocations"].append(
                    tag0 | {"blocks": blocks, "process": name, "base": u, "tilt": v, "sum": u + v}
                )
