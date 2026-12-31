"""One-sided certificates at fixed raw third moments. No stage is replaced."""

import numpy as np


def lower(a, d, u):
    """Lower bound on T inferred from the weakest possible sign alignment."""
    lo = np.zeros_like(a)
    hi = np.maximum(np.abs(a), 1.0)
    for _ in range(60):
        t = (lo + hi) * 0.5
        small = 3 * np.abs(u) * t + np.sqrt(2 * t**3) < np.abs(a)
        lo = np.where(small, t, lo)
        hi = np.where(small, hi, t)
    return np.maximum(lo, d**2)


def assess(raw, w):
    """Nodes in a plane: 00, 10, 01, 11. J may differ at each."""
    n, m, H, P, r, s = np.moveaxis(raw, -1, 0)
    if not (np.isfinite(raw).all() and (n > 0).all() and (P > 0).all() and (w > 0).all()):
        raise ValueError("invalid third-moment input")
    u = m / n
    a = r / n - u**3
    d = s / P - u
    q = w * (H - P - 0.5 * m * u)
    need = 0.5 * w * n * lower(a, d, u)
    # Both sums of each margin must be able to fund both nodes' minimum
    # pressure at once. If not, no choice of the free coefficient can work.
    i = np.array([0, 2, 0, 1])
    j = np.array([1, 3, 2, 3])
    available = q[:, i] + q[:, j]
    required = need[:, i] + need[:, j]
    scale = np.maximum(1.0, np.max(np.abs(q) + np.abs(need), axis=1))
    impossible = np.any(required - available > 1.0e-10 * scale[:, None], axis=1)
    # Construct one test point on the fixed-margin line, not a time step.
    mass = q.sum(1)
    candidate = np.zeros_like(q)
    feasible = (available > 1.0e-10 * scale[:, None]).all(1)
    rows = available[:, [0, 0, 1, 1]]
    cols = available[:, [2, 3, 2, 3]]
    candidate[feasible] = (rows * cols)[feasible] / mass[feasible, None]
    np.testing.assert_allclose(
        (candidate[:, i] + candidate[:, j])[feasible],
        available[feasible],
        rtol=1.0e-11,
        atol=1.0e-14,
    )
    T = 2 * candidate[feasible] / (w * n)[feasible]
    gram = (a[feasible] - 3 * u[feasible] * T) ** 2 / (2 * T**3) + d[feasible] ** 2 / T
    witness = np.zeros(len(q), dtype=bool)
    witness[feasible] = (gram < 1 - 1.0e-10).all(1)
    if (witness & impossible).any():
        raise ValueError("contradictory certificates")
    return impossible, witness, required, available


def valid_planes(u, w):
    ids = np.array([[0, 1, 4, 5], [2, 3, 6, 7]])
    raw = u[:, ids].reshape(-1, 4, 6)
    jac = w[:, ids].reshape(-1, 4)
    valid = np.isfinite(raw).all((1, 2)) & (raw[..., 0] > 0).all(1) & (raw[..., 3] > 0).all(1)
    return raw[valid], jac[valid], int((~valid).sum())


def certificate(u, w):
    if u.shape[-1] == 4:
        return dict.fromkeys(
            (
                "gram_invalid_other",
                "gram_impossible",
                "gram_witness",
                "gram_open",
                "worst_funding_ratio",
            )
        )
    raw, jac, invalid = valid_planes(u, w)
    bad, passed, need, actual = assess(raw, jac)
    return {
        "gram_invalid_other": invalid,
        "gram_impossible": int(bad.sum()),
        "gram_witness": int(passed.sum()),
        "gram_open": int((~(bad | passed)).sum()),
        "worst_funding_ratio": float((need / actual).max())
        if actual.size and (actual > 0).all()
        else None,
    }
