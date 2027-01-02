"""Post hoc: project the zonal charge error through a radial stiffness chain."""

import numpy as np

from gyrofluid import start
from gyrofluid.flux import score
from gyrofluid.geometric import chart
from gyrofluid.spatial import cases
from gyrofluid.spatial.score import require

BANDS = {"x0": (0, 1), "x1": (1, 2), "x2_11": (2, 12), "x12_35": (12, 36)}
MODES = ("mean", "x", "y", "z", "xy", "xz", "yz", "xyz")


def chain(rhs, conductance):
    """Integrate flux differences, then enforce zero potential drop end to end."""
    require(rhs.size == conductance.size + 1 and np.all(conductance > 0), "chain input")
    jumps = np.r_[0.0, np.cumsum(rhs[1:-1])]
    current = np.average(jumps, weights=1 / conductance)
    return np.r_[0.0, np.cumsum((current - jumps) / conductance)[:-1], 0.0]


def solve(geo, metric, rho):
    """Mean in y; retain x,z Gauss structure in the deposition and force."""
    require(rho.shape == (36, 16, 8), "mean charge shape")
    dx, _, dz = start.STEP
    u = chart.SX / np.sqrt(3)
    w = chart.SZ / np.sqrt(3)
    load = np.zeros((37, 17))
    for i, xi in enumerate(((1 - u) / 2, (1 + u) / 2)):
        for j, zeta in enumerate(((1 - w) / 2, (1 + w) / 2)):
            load[i : i + 36, j : j + 16] += (geo[..., 0] * rho * xi * zeta).mean(-1)
    mass = np.diag([2] + [4] * 15 + [2]) + np.diag(np.ones(16), 1) + np.diag(np.ones(16), -1)
    rhs = np.linalg.solve(mass / 6, load.T).T
    potential = np.zeros_like(load)
    for j in range(17):
        for left, right in [(0, 12), (12, 36)] if j in (0, 16) else [(0, 36)]:
            potential[left : right + 1, j] = chain(
                rhs[left : right + 1, j], metric[left:right, j, 0] / dx**2
            )
    potential[:12, 0] = potential[:12, -1]
    gx = np.diff(potential[:3], axis=0)[..., None] / dx
    gz = np.diff(potential[:3], axis=1)[..., None] / dz
    grad_x = 0.5 * ((1 - w) * gx[:, :-1] + (1 + w) * gx[:, 1:])
    grad_z = 0.5 * ((1 - u) * gz[:-1] + (1 + u) * gz[1:])
    return (geo[:2, ..., 5] * grad_x - geo[:2, ..., 3] * grad_z) / geo[:2, ..., 0]


def sources(geo, metric, delta):
    basis = cases._basis()
    coeff = delta @ basis.T / 8
    for band, (l, r) in BANDS.items():
        mask = np.zeros_like(delta)
        for j, mode in enumerate(MODES):
            mask[l:r] = coeff[l:r, :, j, None] * basis[j]
            yield (band, mode), solve(geo, metric, mask)


def groups(values):
    """Overlapping diagnostic sums, never separate causal effects."""
    yield from values.items()
    combined = {"inner": ("x0", "x1"), "outer": ("x2_11", "x12_35"), "domain": tuple(BANDS)}
    for band in (*BANDS, *combined):
        keys = combined.get(band, (band,))
        for mode in ("all", "mean", "nonconstant", "x", "z", "xz"):
            if band in BANDS and mode not in ("all", "nonconstant"):
                continue
            yield (
                (band, mode),
                sum(
                    v
                    for (b, k), v in values.items()
                    if b in keys
                    and (mode == "all" or mode == k or (mode == "nonconstant" and k != "mean"))
                ),
            )


def part(v, name):
    if name == "both":
        return v
    if name == "shared":
        return (v[0] + v[1]) / 2
    return (v[0] - v[1]) / 2


def attribution(tag, g, geo, rho, measured, velocity):
    metric = chart.polarization(g)
    fluid = velocity["model"]
    fixed = velocity["reconstructed"]
    native = velocity["kinetic"]
    model = solve(geo, metric, rho)
    check = solve(geo, metric, measured)
    source = dict(sources(geo, metric, rho - measured))
    discrepancy = max(
        abs(model - fluid).max(),
        abs(check - fixed).max(),
        abs(sum(source.values()) - (fluid - fixed)).max(),
    )
    require(discrepancy < 1.0e-10, "independent zonal velocity mismatch")
    for name in ("both", "shared", "difference"):
        v = part(native, name)
        error = part(fluid - native, name)
        solve_error = part(fixed - native, name)
        denom = np.vdot(error, error)
        for (band, key), values in groups(source):
            a = part(values, name)
            yield tag | {
                "part": name,
                "region": band,
                "mode": key,
                "check": discrepancy,
                "total_rel": score.rms(error) / score.rms(v),
                "fixed_rel": score.rms(solve_error) / score.rms(v),
                "contribution_rel": score.rms(a) / score.rms(v),
                "projection": np.vdot(a, error) / denom,
                "fixed_projection": np.vdot(solve_error, error) / denom,
                "remove_rel": score.rms(error - a) / score.rms(v),
                "keep_rel": score.rms(solve_error + a) / score.rms(v),
            }
