"""E3-3 radial diagnostics. No inference, selection, clipping or late-time resets."""

from dataclasses import dataclass

import numpy as np
from e0 import floor, moment9, reference
from e0.physics import EV

from forecast.data import GRID


@dataclass(frozen=True)
class Plane:
    fields: np.ndarray  # T,9,X,Y at the E0 midplane index
    exb: np.ndarray  # T,X,Y signed radial velocity, m/s
    grad_b: np.ndarray  # X,Y, multiply by signed perpendicular temperature in eV
    weight: np.ndarray  # X,Y, normalized at each radius


def midplane(fields, geometry, ix):
    """Extend the E0 radial drift stencil to any interior cells; do not use future drifts."""
    if fields.ndim != 5 or fields.shape[1:] != (9, *GRID):
        raise ValueError("Wrong moment grid")
    ix = np.asarray(ix)
    if ix.ndim != 1 or not np.all((0 < ix) & (ix < GRID[0] - 1)):
        raise ValueError("Use interior radial cells")
    x, y, z = (geometry[k] for k in "xyz")
    _, iz = reference.midplane(x, z)

    def cut(arr, k=iz):
        return np.take(arr[..., k], ix, axis=-2).astype("f8")

    # (b × ∂f)^x uses only y and z derivatives. E0 uses np.gradient, including
    # its one-sided endpoint convention, not a periodic FFT derivative.
    b, jac = cut(geometry["bmag"]), cut(geometry["jacobgeo"])
    _, by, bz = cut(geometry["b_i"])
    if not np.all((b > 0) & (jac > 0)):
        raise ValueError("Nonphysical geometry")

    def radial(f):
        dz = (cut(f, iz + 1) - cut(f, iz - 1)) / (z[iz + 1] - z[iz - 1])
        dy = np.gradient(cut(f), y[1] - y[0], axis=-1)
        return by * dz - bz * dy

    exb = radial(fields[:, 8]) / (jac * b)
    grad_b = radial(geometry["bmag"]) / (jac * b**2)
    jac[:, [0, -1]] *= 0.5
    return Plane(cut(fields), exb, grad_b, jac / jac.sum(axis=-1, keepdims=True))


def moments(x, w):
    """Population statistics over time and binormal position, separately for each radius."""
    mean = floor.average(x, w)
    dx = x - mean[:, None]
    rms = np.sqrt(floor.average(dx**2, w))
    if not np.all(np.isfinite(rms) & (rms > 0)):
        raise ValueError("Undefined skewness at a radius")
    skew = floor.average((dx / rms[:, None]) ** 3, w)
    return mean, dx, rms, skew


def statistics(d, exb, w):
    """Use each window's own local means, including when leaving out a time block."""
    ne, dn, sn, skew = moments(d["ne"], w)
    _, dv, sv, _ = moments(exb, w)
    _, _, sp, _ = moments(d["phi"], w)
    te = floor.average(d["Te"], w)
    if not np.all((ne > 0) & (te > 0)):
        raise ValueError("Undefined relative RMS")
    burst = dn * dv
    turbulent, _, _, flux_skew = moments(burst, w)
    result = {
        "ne_rel": sn / ne,
        "phi_rel": sp / te,  # phi [V], Te [eV]
        "ne_skew": skew,
        "exb_turb": turbulent,
        "exb_skew": flux_skew,
        "exb_mean": floor.average(d["ne"] * exb, w),
        "exb_corr": turbulent / (sn * sv),
        "vr_rms": sv,
        "ne": ne,
        "Te": te,
        "Ti": floor.average(d["Ti"], w),
    }
    for tag in ("e", "i"):
        gamma = d["Gamma" + tag]
        result["Gamma" + tag] = floor.average(gamma, w)
        result["Q" + tag] = floor.conductive(d["T" + tag], gamma, w)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite radial profile")
    return result


def sampling(d, exb, w):
    """Drift and sampling flags on the moments entering each estimator, not raw cell counts."""
    flags = {}

    def add(key, x):
        series = np.sum(x * w, axis=-1)
        qc = [floor.block_check(s) for s in series.T]
        flags[key] = np.array([[r["under_sampled"], r["drift_flag"]] for r in qc])

    dn = floor.centered(d["ne"], w)
    dv = floor.centered(exb, w)
    add("ne", d["ne"])
    add("Te", d["Te"])
    add("Ti", d["Ti"])
    add("ne_rel", dn**2)
    add("phi_rel", floor.centered(d["phi"], w) ** 2)
    add("vr_rms", dv**2)
    add("ne_skew", dn**3)
    add("exb_turb", dn * dv)
    add("exb_mean", d["ne"] * exb)
    centred = floor.centered(dn * dv, w)
    add("variance", centred**2)
    add("exb_skew", centred**3)
    for tag in ("e", "i"):
        gamma = d["Gamma" + tag]
        add("Gamma" + tag, gamma)
        add("Q" + tag, 1.5 * EV * floor.centered(d["T" + tag], w) * floor.centered(gamma, w))
    flags["ne_rel"] |= flags["ne"]
    flags["phi_rel"] |= flags["Te"]
    flags["ne_skew"] |= flags["ne_rel"]
    flags["exb_corr"] = flags["ne_rel"] | flags["vr_rms"] | flags["exb_turb"]
    flags["exb_skew"] |= flags.pop("variance") | flags["exb_corr"]
    return flags


def window(plane):
    """One 200 µs window. Keep nonphysical temperatures visible; never repair or clip."""
    x, v, w = plane.fields, plane.exb, plane.weight
    if (
        x.shape != (reference.WINDOW, 9, *w.shape)
        or v.shape != (len(x), *w.shape)
        or not np.all(w > 0)
        or not np.allclose(w.sum(axis=-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid support or weights")
    invalid = moment9.nonpositive(x).sum(axis=(0, 3))
    d = moment9.diagnostics(x, v, plane.grad_b)
    estimates = statistics(d, v, w)
    flags = sampling(d, v, w)
    # Delete whole time blocks, never individual cells. Recenter and renormalize every time.
    blocks = np.arange(len(x)) // floor.BLOCK
    replicates = []
    for block in np.unique(blocks):
        keep = blocks != block
        subset = {k: a[keep] for k, a in d.items()}
        replicates.append(statistics(subset, v[keep], w))
    errors = {}
    for key in estimates:
        values = np.stack([r[key] for r in replicates])
        errors[key] = np.sqrt(len(values) - 1) * values.std(axis=0)
    return estimates, errors, flags, invalid
