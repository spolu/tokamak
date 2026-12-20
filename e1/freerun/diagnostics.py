"""E3-3. Native field forecasts, physical validity, and E0-compatible windows."""

import numpy as np
from e0 import floor, moment9, reference, review

from forecast.data import GRID

from .inputs import STEPS

LEADS_US = (2, 4, 8, 16, 32, 64, 128)


def first_crossing(correlations):
    """Strictly below 0.5 at a saved lead; never interpolate over an undefined value."""
    for lead, rho in enumerate(correlations, 1):
        if rho is None:
            return {"status": "undefined", "lead_us": None}
        if rho < 0.5:
            return {"status": "crossed", "lead_us": 2 * lead}
    return {"status": "not_reached", "lead_us": None}


def horizon(last, truth, prediction, std):
    """All arguments in native units. Compare Gkeyll to its own state at the same origin."""
    if (
        truth.shape != prediction.shape
        or last.shape != truth.shape[1:]
        or not 1 <= len(truth) <= STEPS
    ):
        raise ValueError("Need matched leads")

    def fluctuations(x):
        return x - x.mean(axis=2, keepdims=True, dtype=np.float64)

    def rms(x):
        return np.sqrt(np.mean(x**2, axis=(1, 2, 3)))

    def ratio(a, b):
        return [float(x / y) if y > 0 else None for x, y in zip(a, b, strict=True)]

    initial = fluctuations(last)
    rows = []
    for lead, (target, output) in enumerate(zip(truth, prediction, strict=True), 1):
        y = fluctuations(target)
        z = fluctuations(output)
        power = rms(y)

        def correlation(x, y=y, power=power):
            return ratio(np.mean(x * y, axis=(1, 2, 3)), rms(x) * power)

        error = ((output.astype("f8") - target) / std[:, None, None, None]) ** 2
        rows.append(
            {
                "lead_us": 2 * lead,
                "mse": error.mean(axis=(1, 2, 3)).tolist(),
                "radial_mse": error.mean(axis=(2, 3)).tolist(),
                "correlation": correlation(z),
                "gkeyll": correlation(initial),
                "retained_rms": ratio(rms(z), power),
            }
        )
    out = {"leads": rows, "complete": len(rows) == STEPS}
    for key in ("correlation", "gkeyll"):
        out[key + "_crossings"] = [
            first_crossing(series) for series in zip(*(row[key] for row in rows), strict=True)
        ]
        if not out["complete"]:
            for crossing in out[key + "_crossings"]:
                if crossing["status"] == "not_reached":
                    crossing["status"] = "truncated"
    return out


def validity(fields, ix, iz):
    """Report each lead and radius. Undefined temperatures count as bad density, not twice."""
    bad = moment9.nonpositive(fields)
    by_x = bad.sum(axis=(3, 4))
    plane = np.take(bad[..., iz], ix, axis=2).sum(axis=-1)
    leads = np.flatnonzero(by_x.any(axis=(1, 2)))
    return {
        "by_lead_and_x": by_x.tolist(),
        "plane_by_lead_and_radius": plane.tolist(),
        "first_invalid_lead": int(leads[0] + 1) if len(leads) else None,
        "fraction": bad.mean(axis=(0, 2, 3, 4)).tolist(),
        "plane_counts": plane.sum(axis=(0, 2)).tolist(),
    }


def plane(fields, geometry):
    """E0 reference.plane stencils, using only this trajectory's own potential and moments."""
    if fields.shape != (STEPS, 9, *GRID) or not np.isfinite(fields).all():
        raise ValueError("Bad physical window")
    x, y, z = (geometry[k] for k in "xyz")
    ix, iz = reference.midplane(x, z)
    dy = y[1] - y[0]

    def cut(arr, i=ix, k=iz):
        return np.take(arr[..., k], i, axis=-2).astype("f8")

    def gradient(arr):
        dx = (cut(arr, ix + 1) - cut(arr, ix - 1)) / (x[ix + 1] - x[ix - 1])[:, None]
        dz = (cut(arr, ix, iz + 1) - cut(arr, ix, iz - 1)) / (z[iz + 1] - z[iz - 1])
        return np.stack((dx, np.gradient(cut(arr), dy, axis=-1), dz), axis=-1)

    b, jac = cut(geometry["bmag"]), cut(geometry["jacobgeo"])
    if not (np.all(jac > 0) and np.all(b > 0)):
        raise ValueError("Invalid geometry")
    cov = np.moveaxis(cut(geometry["b_i"]), 0, -1)
    exb = np.cross(cov, gradient(fields[:, 8])) / (jac * b)[..., None]
    gb = np.cross(cov, gradient(geometry["bmag"]))[..., 0] / (jac * b**2)
    packed = np.moveaxis(cut(geometry["gij"]), 0, -1)
    metric = np.linalg.inv(packed[..., [[0, 1, 2], [1, 3, 4], [2, 4, 5]]])
    vel = np.einsum("tlyi,lyij->tlyj", exb, np.linalg.cholesky(metric))
    jac[:, [0, -1]] *= 0.5
    w = jac / jac.sum(axis=-1, keepdims=True)
    return dict(
        moment9.diagnostics(cut(fields), exb[..., 0], gb),
        velocity=vel,
        weight=w,
        dy_m=dy,
        x_m=x[ix],
    )


def compare(left, right, thresholds):
    """Reuse E0's A/B schema: internal 'A' always denotes the left operand, even for C–B."""
    data = {}
    for key in left:
        if key in ("weight", "x_m", "dy_m"):
            if not np.array_equal(left[key], right[key]):
                raise ValueError("Different geometry")
            data[key] = left[key]
        else:
            data[key] = np.concatenate((left[key], right[key]))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        pair = floor.pair(data, thresholds)
        review.check_transport(data, pair)
    return pair
