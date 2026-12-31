"""Static one-cell checks. Rows use x + 2*y + 4*z; columns n,m,H,P[,R30,R11]."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

# Tensor product of the linear Lagrange basis at ±1/sqrt(3), evaluated at ±1.
_LINE = (1 + np.sqrt(3) * np.array([[1, -1], [-1, 1]])) / 2
_VERTEX = np.kron(_LINE, np.kron(_LINE, _LINE))
_Y = (np.arange(8) >> 1) & 1
_SIGN = np.array([1, -1, 1, -1, -1, 1, -1, 1])


def _cell(u):
    u = np.asarray(u, dtype=float)
    if u.shape not in ((8, 4), (8, 6)) or not np.isfinite(u).all():
        raise ValueError("expected eight finite four- or six-moment states")
    return u


def vertices(u):
    """Extrapolate conserved states, not temperatures."""
    return _VERTEX @ _cell(u)


def primitive(u):
    """Return n, velocity, T_parallel, T_perp in the last axis."""
    n, m, energy, p = np.moveaxis(np.asarray(u, dtype=float)[..., :4], -1, 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v = m / n
        return np.stack((n, v, 2 * (energy - p) / n - v**2, p / n), axis=-1)


def positive(u):
    """Low-moment primitive screen, independent of the assumed fourth moments."""
    z = primitive(u)
    return np.isfinite(z).all(axis=-1) & (z[..., [0, 2, 3]] > 0).all(axis=-1)


def ellipse(u):
    """Six-moment Gram condition: F <= 1; invalid states return infinity."""
    u = np.asarray(u, dtype=float)
    if u.shape[-1] != 6:
        raise ValueError("ellipse requires raw six-moment states")
    n, v, t, _ = np.moveaxis(primitive(u), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        a = u[..., 4] / n - v**3 - 3 * v * t
        d = u[..., 5] / u[..., 3] - v
        f = a**2 / (2 * t**3) + d**2 / t
    return np.where(positive(u) & np.isfinite(f), f, np.inf)


def _directions(j):
    j = np.asarray(j, dtype=float)
    if j.shape != (8,) or not np.isfinite(j).all() or not (j > 0).all():
        raise ValueError("expected eight finite positive Jacobians")
    if not np.array_equal(j, j[np.arange(8) ^ 2]):
        raise ValueError("Jacobian must be y-independent")
    return (_SIGN / j)[:, None] * np.eye(2)[_Y]


def correct(u, j, t):
    """Return a Gauss copy with JH shifted by ±t[y] on each x,z plane."""
    out = _cell(u).copy()
    out[:, 2] += _directions(j) @ t
    return out


@dataclass(frozen=True)
class Result:
    domain: str
    feasible: bool | None
    margin: float | None = None
    t: np.ndarray | None = None
    residual: float | None = None


def solve(u, j, *, active=False):
    """Maximize minimum T_parallel over two free JH transfers, not the Gram test.

    Optionally check active y endpoints before falling back to Gauss
    points when full vertex density fails. Fixed n or P failure leaves
    no LP. A near-zero optimum gives feasible=None, not a strict witness. The
    residual checks the scaled primal/dual fit and reconstructed temperature.
    """
    u = _cell(u)
    directions = _directions(j)
    v = vertices(u)
    if (v[:, 0] <= 0).any():
        domain, points = "gauss", u
        if active:
            interp = np.kron(np.eye(2), np.kron(_LINE, np.eye(2)))
            if np.all((interp @ u)[:, 0] > 0):
                domain, points = "active", interp @ u
                directions = interp @ directions
    else:
        domain, points = "vertices", v
        directions = _VERTEX @ directions
    if (points[:, [0, 3]] <= 0).any():
        return Result(domain, False)

    n, velocity, temp, perp = primitive(points).T
    slope = 2 * directions / n[:, None]
    scale = max(abs(temp).max(), (velocity**2).max(), perp.max())
    transfer = scale / abs(slope).max()
    # min -q subject to q <= (T_i + slope_i @ t)/scale. All variables free.
    a = np.column_stack((-slope * transfer / scale, np.ones(8)))
    b = temp / scale
    c = np.array([0, 0, -1])
    lp = linprog(
        c,
        A_ub=a,
        b_ub=b,
        bounds=(None, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    t, q = transfer * lp.x[:2], lp.x[2]
    trial = correct(u, j, t)
    if domain == "active":
        trial = interp @ trial
    measured = primitive(vertices(trial) if domain == "vertices" else trial)[:, 2].min()
    dual = lp.ineqlin.marginals
    residual = float(
        np.max(
            [
                (a @ lp.x - b).max(),
                dual.max(),
                abs(a.T @ dual - c).max(),
                abs(b @ dual + q),
                abs(measured / scale - q),
            ]
        )
    )
    if not np.isfinite(residual) or residual > 1e-9:
        raise RuntimeError(f"pressure LP residual {residual}")
    feasible = None if abs(q) <= 1e-9 else bool(q > 0)
    return Result(domain, feasible, float(q * scale), t, residual)
