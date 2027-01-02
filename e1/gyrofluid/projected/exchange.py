"""Mean-flow exchange at each snapshot and finite-bin joint power changes."""

import numpy as np

from gyrofluid import start
from gyrofluid.flux import pair
from gyrofluid.projected import budget, reference
from gyrofluid.slope import resolve
from gyrofluid.spatial.score import require

US = start.CS * 1.0e-6


def instantaneous(tag, geo, n, phi, coeff, tables):
    v = resolve.flow(geo, phi)
    parity = abs(v - v[..., np.arange(8) ^ 2]).max()
    require(parity < 1.0e-10, "mean velocity has y variation")
    u = pair.split(coeff[:2])
    a = u[0, :, 1]
    b = u[1, :, 4]
    frequency = np.sqrt(3) * (1 - np.cos(2 * np.pi * 11 / 24)) / start.STEP[1]
    omega = frequency * (v[0] - v[1]).mean(-1) * US / 2
    ex = -omega * b
    ey = omega * a
    raw = reference.transport(geo[:2], n[:2], phi[:2]) * US
    residual = max(abs(ex - raw[:, 0, 1, 1, 4]).max(), abs(ey - raw[:, 1, 4, 0, 1]).max())
    require(residual < 1.0e-11, "cross response mismatch")
    all_rates = raw.sum(axis=(-2, -1)).swapaxes(0, 1)
    x, y = all_rates[0, :, 1], all_rates[1, :, 4]
    power = np.vdot(a, a).real + np.vdot(b, b).real
    require(power > 0.0, "zero joint power")

    def per_us(p, q):
        return 2 * np.vdot(p, q).real / power

    cross_x = per_us(a, ex)
    cross_xy = per_us(b, ey)
    np.testing.assert_allclose(cross_x + cross_xy, 0.0, atol=1.0e-12)
    total = 2 * np.vdot(u, all_rates).real / np.vdot(u, u).real
    require(abs(total) < 1.0e-9, "non-skew central action")
    tables["exchange"].append(
        tag
        | {
            "parity_error": parity,
            "rate_error": residual,
            "omega_min": omega.min(),
            "omega_max": omega.max(),
            "x_from_xy": cross_x,
            "xy_from_x": cross_xy,
            "mean_x": per_us(a, x),
            "mean_xy": per_us(b, y),
            "mean_joint": per_us(a, x) + per_us(b, y),
            "mean_all": total,
            "x_share": np.vdot(a, a).real / power,
        }
    )


def allocate(tag, seed, bins, matrix, tables):
    def targets(u):
        v = pair.split(u)
        return np.stack((v[0, :, 1], v[1, :, 4]))

    for blocks in (1, 2, 5, 10):
        initial = targets(seed[:2])
        now = initial
        width = 10 // blocks
        for i in range(blocks):
            sl = slice(1 + i * width, 1 + (i + 1) * width)
            delta = targets(bins[sl].sum(0))
            mat = matrix[sl].sum(0)
            cross = np.stack((mat[:, 0, 1, 1, 4], mat[:, 1, 4, 0, 1]))
            states = {k: delta[..., list(v)].sum(-1) for k, v in budget.GROUPS.items()}
            power = np.vdot(now, now).real
            require(power > 0, "unresolved pair")
            total = delta[..., 59]
            after = now + total
            np.testing.assert_allclose(sum(states.values()), total, atol=1e-12, rtol=1e-10)
            states.update(
                total=total,
                cross=cross,
                other_mean=states["mean_y"] - cross,
                penalty_x01=delta[..., 13],
                penalty_x12=delta[..., 21],
                drive_xy=delta[..., [0, 8, 16, 24, 48]].sum(-1),
            )
            net = 0.0
            for k, change in states.items():
                x, y = ((now + after).conj() * change).real.sum(1) / power
                if k in budget.GROUPS:
                    net += x + y
                tables["joint"].append(
                    tag
                    | {
                        "blocks": blocks,
                        "block": i + 1,
                        "process": k,
                        "x": x,
                        "xy": y,
                        "joint": x + y,
                        "relative_to_initial": (x + y) * power / np.vdot(initial, initial).real,
                    }
                )
            np.testing.assert_allclose(
                net, np.vdot(after, after).real / power - 1.0, rtol=0.0, atol=2.0e-8
            )
            now = after
