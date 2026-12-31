"""Low-order feasibility at recorded failed stages. Never update states."""

import numpy as np


def bounds(q):
    """Rows are x,z planes with x-fast node order 00, 10, 01, 11."""
    q00, q10, q01, q11 = q.T
    lo = -np.minimum(q00, q11)
    hi = np.minimum(q01, q10)
    possible = lo < hi
    pairs = np.stack((q00 + q10, q01 + q11, q00 + q01, q10 + q11))
    if not np.array_equal(possible, (pairs > 0).all(axis=0)):
        raise ValueError("incompatible marginal check")
    zero = -(q00 - q10 - q01 + q11) / 4
    return lo, hi, possible, ((lo < zero) & (zero < hi))


def certificate(u, w):
    if (
        u.ndim != 3
        or u.shape[1] != 8
        or u.shape[2] < 4
        or w.shape != u.shape[:2]
        or not np.all(np.isfinite(w) & (w > 0))
    ):
        raise ValueError("plane layout")
    ids = np.array([[0, 1, 4, 5], [2, 3, 6, 7]])
    planes = u[:, ids, :4].reshape(-1, 4, 4)
    jac = w[:, ids].reshape(-1, 4)
    n, m, E, P = np.moveaxis(planes, -1, 0)
    good = np.isfinite(planes).all(axis=(1, 2)) & (n > 0).all(1) & (P > 0).all(1)
    q = jac[good] * (E[good] - P[good] - 0.5 * m[good] ** 2 / n[good])
    if not np.isfinite(q).all():
        raise ValueError("nonfinite parallel thermal energy")
    bad = (q <= 0).any(1)
    lo, hi, possible, zero = bounds(q[bad])
    need = np.maximum(np.maximum(lo, -hi), 0.0)
    fraction = 2 * need[possible] / q[bad][possible].sum(1)
    return {
        "planes": len(planes),
        "invalid_other": int((~good).sum()),
        "invalid_pressure": int(bad.sum()),
        "feasible": int(possible.sum()),
        "zero_mixed_positive": int(zero.sum()),
        "min_fraction": float(fraction.min()) if len(fraction) else None,
        "max_fraction": float(fraction.max()) if len(fraction) else None,
    }
