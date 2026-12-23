"""E10 XL: signed ion heat contributions at the outboard midplane, in kW/m²."""

from pathlib import Path

import numpy as np
import torch
from forecast import data
from forecast.exports import cohort
from freerun import fidelity, radial

from e0 import floor, moment9, reference
from e0.physics import EV, MASS

NAME = "faft-zero-xl-400k"
SITES = (5, 12, 26)
WINDOW = 200
UNIT = EV / 1000


def cases(root: Path, panel, group):
    """The eight pilots and the already authenticated last 200 validation frames only."""
    receipts = root / "h1/receipts"
    if group == "pilot":
        markers = dict(zip(cohort("train32"), panel.scales.markers, strict=True))
    elif group == "validation":
        markers = dict(zip(cohort(group), panel.validation, strict=True))
        proofs = fidelity.tails(root / "fig11", cohort(group))
    else:
        raise ValueError("Unsupported panel")
    for case in cohort(group):
        if group == "pilot":
            run = data.load(root / "inputs", case)
            if run.marker_sha256 != markers[case]:
                raise ValueError("Changed pilot")
        else:
            run = fidelity.window(receipts, root / "fig11", case, markers[case], proofs[case.sid])
        with np.load(receipts / case.prefix / "core/geometry.npz", allow_pickle=False) as g:
            geo = {k: g[k] for k in ("x", "y", "z", "jacobgeo", "bmag", "b_i")}
        frames = run.frame[-WINDOW:]
        if len(frames) != WINDOW or not np.all(np.diff(frames) == 1):
            raise ValueError("Broken clock")
        reference.reference_revision(run.revision[-WINDOW:], frames)
        yield run, geo


def reduce_window(fields, geo):
    """Y and time covariance with joint centering; keep both E×B and grad-B in heat."""
    ix = np.array([i + d for i in SITES for d in (-1, 0, 1)])
    plane = radial.midplane(fields, geo, ix)
    w = plane.weight
    d = moment9.diagnostics(plane.fields, plane.exb, plane.grad_b)
    n, gamma = d["ni"], d["Gammai"]
    par, perp = d["Tpari"], d["Tperpi"]
    a = floor.conductive(par, gamma, w) / 3000
    b = floor.conductive(perp, gamma, w) / 1500
    heat = floor.conductive(d["Ti"], gamma, w) / 1000
    np.testing.assert_allclose(a + b, heat, atol=1e-10, rtol=1e-11)
    turbulent = floor.conductive(n, plane.exb, w) / 1500  # e Γ_t / 1000
    density = floor.average(n, w)
    gap = floor.average(perp - par, w)
    temp = floor.average(d["Ti"], w)
    # Mixing-length comparison: displace n and the temperature difference together.
    loc = np.arange(1, len(ix), 3)
    dn = density[loc + 1] - density[loc - 1]
    if np.any(dn == 0):
        raise ValueError("Undefined gradient ratio")
    slope = -density[loc] * (gap[loc + 1] - gap[loc - 1]) / dn
    result = {
        "par": a[loc],
        "perp": b[loc],
        "Q": heat[loc],
        "P": ((2 * a - b) / 3)[loc],
        "X": (gap * turbulent)[loc],
        "iso": (temp * turbulent)[loc],
        "signed": (UNIT * gap * floor.average(gamma, w))[loc],
        "gradient": slope * turbulent[loc] / 3,
        "gap": gap[loc],
        "eGamma": turbulent[loc],
    }
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Nonfinite measurement")
    return result


def readout(z, scales, geo):
    """Differentiable single-frame version, x=12; use only the midplane and z neighbors."""
    radii, iz = reference.midplane(geo["x"], geo["z"])
    if tuple(radii) != SITES or iz != 8 or z.shape != (9, *data.GRID):
        raise ValueError("Unexpected readout grid")
    x = 12
    fields = z[:, x, :, iz - 1 : iz + 2] * torch.tensor(scales.std)[:, None, None]
    fields = fields + torch.tensor(scales.mean)[:, None, None]
    n, m1, m2a, m2b = fields[1:8:2, :, 1]
    if torch.any(n <= 0):
        raise ValueError("Nonpositive ion density")
    a = MASS["ion"] / EV * (m2a / n - (m1 / n).square())
    b = MASS["ion"] / (2 * EV) * m2b / n
    j, mag = [torch.as_tensor(geo[k][x, :, iz], dtype=z.dtype) for k in ("jacobgeo", "bmag")]
    by, bz = torch.as_tensor(geo["b_i"][1:, x, :, iz], dtype=z.dtype)
    weight = j.clone()
    weight[[0, -1]] *= 0.5
    weight /= weight.sum()

    def avg(value):
        return torch.dot(value, weight)

    def cov(left, right):
        return avg((left - avg(left)) * (right - avg(right)))

    def cross(field):
        dy = torch.gradient(field[:, 1], spacing=float(geo["y"][1] - geo["y"][0]))[0]
        dz = (field[:, 2] - field[:, 0]) / (geo["z"][iz + 1] - geo["z"][iz - 1])
        return (by * dz - bz * dy) / (j * mag)

    v = cross(fields[8])
    drift = b * cross(torch.as_tensor(geo["bmag"][x, :, iz - 1 : iz + 2], dtype=z.dtype)) / mag
    gamma = n * (v + drift)
    gap = avg(b - a)
    # Detach v in the last two readouts to test the non-velocity part of the tangent.
    return {
        "P": UNIT / 3 * cov(a - b, gamma),
        "X": UNIT * gap * cov(n, v),
        "Q": UNIT * cov(0.5 * a + b, gamma),
        "iso": UNIT * avg((a + 2 * b) / 3) * cov(n, v),
        "P_fixed": UNIT / 3 * cov(a - b, n * (v.detach() + drift)),
        "X_fixed": UNIT * gap * cov(n, v.detach()),
    }
