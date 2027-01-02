"""Independent face calculation at the common origin, using Q1 modal traces."""

import numpy as np

from gyrofluid import start
from gyrofluid.flux import budget
from gyrofluid.geometric import chart
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require


def trace(u, axis, side):
    sign = 1 << axis
    low = np.flatnonzero((np.arange(8) & sign) == 0)
    a, b = u[..., low], u[..., low + sign]
    return 0.5 * ((a + b) + side * np.sqrt(3) * (b - a))


def gradient(phi):
    # Convert the eight samples to tensor P1 coefficients. Differentiate the
    # polynomial at the quadrature points, independently of nodal differences.
    basis = cases._basis()
    coeff = phi @ basis.T / 8
    pieces = []
    for i, dx in enumerate(start.STEP):
        sign = basis[1 + i]
        # Any monomial containing this axis changes sign on its node pairs.
        active = basis[:, 0] != basis[:, 1 << i]
        matrix = basis * sign[None, :] * (2 * np.sqrt(3) / dx)
        pieces.append(coeff[..., active] @ matrix[active])
    return np.stack(pieces, axis=-1)


def direct(g, packet, phi):
    # Shape [x,z,y,node], only the two receiving rings and the outer neighbour.
    geo = chart.nodal(g)[:3, :, None]
    jac = geo[..., 0]
    n, m, h, p = np.moveaxis(packet[0, :3, ..., :4], -1, 0)
    v = m / n
    t = 2 * (h - p) / n - v**2
    a = np.cross(geo[..., 3:6], gradient(phi[:3]))
    results = {}
    for k in (0, 1):
        w = a[..., k]
        c = geo[..., 6 + k]
        b = geo[..., 9 + k]
        speed = abs(w) + abs(c) * (v * v + 6 * t + 4 * abs(v) * np.sqrt(t)) + abs(b) * 3.5 * p / n
        lo = np.flatnonzero((np.arange(8) & (1 << k)) == 0)
        bound = np.maximum(speed[..., lo], speed[..., lo + (1 << k)])
        mean = n.mean(2, keepdims=True)
        flow = w.mean(2, keepdims=True)
        drive = (w - flow) * mean

        def pair(left, right, index, axis=k):
            if axis == 0:
                return left[index], right[index + 1]
            return left[index], np.roll(right[index], -1, axis=1)

        def centered(q, index, axis=k):
            left, right = pair(trace(q, axis, 1), trace(q, axis, -1), index)
            return (left + right) * 0.5

        for x in (0, 1):
            l, r = pair(bound, bound, x)
            nl, nr = pair(trace(n, k, 1), trace(n, k, -1), x)
            wl, wr = pair(trace(w, k, 1), trace(w, k, -1), x)
            jump = -np.maximum(l, r) * (nr - nl) * 0.5
            correct = (nl * wl + nr * wr) * 0.5 - centered(n * w, x)
            fields = {
                "drive": centered(drive, x),
                "zonal": centered(n * flow, x),
                "product": centered((n - mean) * (w - flow), x),
                "magnetic": centered(-2 * (h - p) * c - p * b, x),
                "penalty": jump,
                "delta": correct,
            }
            # Inverse Jacobians appear in the lift at Gauss sites, not in the traces.
            for key, face in fields.items():
                normal = 1 / start.STEP[k]
                neg = -(trace(1 / jac, k, 1)[x] * face).mean(-1) * normal
                if k == 1:
                    results[x, "y", key] = neg - np.roll(neg, 1, axis=1)
                else:
                    results[x, "x01" if not x else "x12", key] = neg
                    if not x:
                        results[1, "x01", key] = (trace(1 / jac, 0, -1)[1] * face).mean(-1) * normal
    return results


def check(g, packet, phi, array, scheme):
    ref = direct(g, packet, phi)
    records = []
    for (x, group, component), expected in ref.items():
        if component == "delta":
            if scheme not in {"x01": "IXM", "x12": "OXM", "y": "YM"}[group]:
                expected = expected * 0
            actual = sum(
                array[x, :, :, budget.LABELS.index((group, t))]
                for t in ("drive_delta", "other_delta")
            )
        else:
            if component == "penalty" and scheme == ("B" if group == "y" else "D"):
                expected = 0.5 * expected
            actual = array[x, :, :, budget.LABELS.index((group, component))]
        err = abs(expected - actual).max()
        require(err < 5.0e-10, "independent face mismatch")
        records.append({"x": x, "group": group, "component": component, "max_error": err})
    return records
