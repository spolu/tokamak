"""Numerical refinement of undecided fixed-raw-third pressure planes."""

import numpy as np

from gyrofluid.geometric import mixed, thirds


def refine(raw, w, depth=16):
    """Cover the whole admissible mixed-coefficient interval, not a grid of points.

    On a temperature interval, bound absolute numerators downwards
    and denominators upwards. A single impossible node excludes the
    entire interval. Keep unresolved intervals at the maximum depth.
    """
    no, yes, _, _ = thirds.assess(raw, w)
    result = yes.astype(int) - no.astype(int)
    n, m, H, P, r, s = np.moveaxis(raw, -1, 0)
    u = m / n
    a = r / n - u**3
    d = s / P - u
    q = w * (H - P - 0.5 * m * u)
    lo, hi, valid, _ = mixed.bounds(q)
    # Nonpositive margins cannot support four strictly positive T's.
    # Preserve the raw ledger classification separately.
    result[~valid] = -1
    delta = np.array([1.0, -1.0, -1.0, 1.0])
    # Each active interval retains the index of the exact source plane.
    idx = np.flatnonzero(result == 0)
    left, right = lo[idx], hi[idx]
    for _ in range(depth):
        if not len(idx):
            break
        mid = 0.5 * (left + right)

        def T(z, idx=idx):
            return 2 * (q[idx] + z[:, None] * delta) / (w[idx] * n[idx])

        t = T(mid)
        x, y = T(left), T(right)
        low, high = np.minimum(x, y), np.maximum(x, y)
        with np.errstate(divide="ignore", invalid="ignore"):
            G = (a[idx] - 3 * u[idx] * t) ** 2 / (2 * t**3) + d[idx] ** 2 / t
            l, r0 = a[idx] - 3 * u[idx] * low, a[idx] - 3 * u[idx] * high
            # Distance of the affine range from zero (0 if signs differ).
            gap = np.maximum(0, np.maximum(np.minimum(l, r0), np.minimum(-l, -r0)))
            lower = gap**2 / (2 * high**3) + d[idx] ** 2 / high
        feasible = ((t > 1.0e-12) & (G < 1 - 1.0e-8)).all(1)
        impossible = ((high > 1.0e-12) & (lower > 1 + 1.0e-8)).any(1)
        if np.any(feasible & impossible):
            raise ValueError("interval contradiction")
        result[idx[feasible]] = 1
        keep = (~impossible) & (result[idx] == 0)
        unseen = np.setdiff1d(idx, idx[keep])
        result[unseen[result[unseen] == 0]] = -1
        idx = np.tile(idx[keep], 2)
        left = np.concatenate((left[keep], mid[keep]))
        right = np.concatenate((mid[keep], right[keep]))
        if len(idx) > 100000:
            break
    return result


def refine_undecided(u, w):
    if u.shape[-1] == 4:
        return dict.fromkeys(("interval_impossible", "interval_witness", "interval_open"))
    raw, jac, _ = thirds.valid_planes(u, w)
    result = refine(raw, jac)
    return {
        "interval_impossible": int((result < 0).sum()),
        "interval_witness": int((result > 0).sum()),
        "interval_open": int((result == 0).sum()),
    }
