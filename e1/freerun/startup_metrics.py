"""E3B measurements on simulation age, never rollout step. Results here stay private."""

import numpy as np
from e0 import floor, moment9, reference

from forecast.data import GRID

from . import radial

INTERIOR = np.arange(1, GRID[0] - 1)
METRICS = (
    "ne",
    "Te",
    "Ti",
    "ne_rel",
    "phi_rel",
    "ne_skew",
    "exb_turb",
    "exb_skew",
    "exb_mean",
    "exb_corr",
    "vr_rms",
    "Gammae",
    "Gammai",
    "Qe",
    "Qi",
)
TRACE = ("ne", "Te", "Ti", "ne_rms", "phi_rms", "exb_turb", "Gammae", "Gammai", "vy")
A = slice(300, 400)
B = slice(400, 500)


def history_stats(p):
    """Four inputs, equally weighted. Constant fields have zero RMS but no skewness."""
    v, w = p.exb, p.weight
    d = moment9.diagnostics(p.fields, v, p.grad_b)

    def avg(x):
        return floor.average(x, w)

    def centered(x):
        same = np.ptp(x, axis=(0, 2)) == 0
        return np.where(same[None, :, None], 0.0, floor.centered(x, w))

    def ratio(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)

    def skew(x):
        return ratio(avg(x**3), avg(x**2) ** 1.5)

    dn, dv = centered(d["ne"]), centered(v)
    sn, sv = np.sqrt(avg(dn**2)), np.sqrt(avg(dv**2))
    product = dn * dv
    values = {k: avg(d[k]) for k in ("ne", "Te", "Ti", "Gammae", "Gammai")}
    values.update(
        ne_rel=ratio(sn, values["ne"]),
        phi_rel=ratio(np.sqrt(avg(centered(d["phi"]) ** 2)), values["Te"]),
        ne_skew=skew(dn),
        exb_turb=avg(product),
        exb_skew=skew(centered(product)),
        exb_mean=avg(d["ne"] * v),
        exb_corr=ratio(avg(product), sn * sv),
        vr_rms=sv,
    )
    for tag in ("e", "i"):
        values["Q" + tag] = floor.conductive(d["T" + tag], d["Gamma" + tag], w)
    return np.stack([values[k] for k in METRICS])


def select(p, ix):
    return radial.Plane(p.fields[:, :, ix], p.exb[:, ix], p.grad_b[ix], p.weight[ix])


def profile(x, geo, *, history=False):
    """Keep every radius; mark undefined ratios rather than dropping bad cells."""
    p = radial.midplane(x, geo, INTERIOR)
    invalid = moment9.nonpositive(p.fields).sum(axis=(0, 3))
    est = np.full((len(METRICS), len(INTERIOR)), np.nan)
    se = np.full_like(est, np.nan)
    flags = np.ones((*est.shape, 2), dtype=bool)
    valid = np.flatnonzero(~invalid[:2].any(axis=0))
    if len(valid):
        if history:
            est[:, valid] = history_stats(select(p, valid))
        else:

            def apply(ix):
                try:
                    m, s, q, _ = radial.window(select(p, ix))
                except ValueError as exc:
                    if str(exc) not in ("Undefined skewness at a radius", "Undefined relative RMS"):
                        raise
                    if len(ix) == 1:
                        est[:, ix] = history_stats(select(p, ix))
                    else:
                        for sub in np.array_split(ix, 2):
                            apply(sub)
                    return
                for i, k in enumerate(METRICS):
                    est[i, ix], se[i, ix], flags[i, ix] = m[k], s[k], q[k]

            apply(valid)
    return {"values": est, "se": se, "flags": flags, "invalid": invalid}


def trace(x, geo):
    """Instantaneous binormal statistics; no look-ahead or partial spatial averages."""
    ix, iz = reference.midplane(geo["x"], geo["z"])
    p = radial.midplane(x, geo, ix)
    w = p.weight

    def avg(a):
        return (a * w).sum(axis=-1)

    def fluctuations(a):
        return a - avg(a)[..., None]

    def cut(arr, i=ix, k=iz):
        return np.take(arr[..., k], i, axis=-2).astype("f8")

    # Binormal component of the same E×B drift, in the simulation's y coordinate.
    phi = x[:, 8]
    dx = (cut(phi, ix + 1) - cut(phi, ix - 1)) / (geo["x"][ix + 1] - geo["x"][ix - 1])[:, None]
    dz = (cut(phi, ix, iz + 1) - cut(phi, ix, iz - 1)) / (geo["z"][iz + 1] - geo["z"][iz - 1])
    bx, _, bz = cut(geo["b_i"])
    vy = (bz * dx - bx * dz) / (cut(geo["jacobgeo"]) * cut(geo["bmag"]))
    dn, dv = fluctuations(p.fields[:, 0]), fluctuations(p.exb)
    values = {
        "ne": avg(p.fields[:, 0]),
        "vy": avg(vy),
        "exb_turb": avg(dn * dv),
        "ne_rms": np.sqrt(avg(dn**2)),
        "phi_rms": np.sqrt(avg(fluctuations(p.fields[:, 8]) ** 2)),
    }
    # A nonpositive density blocks the entire time/radius sample, never just one y cell.
    for key in ("Te", "Ti", "Gammae", "Gammai"):
        values[key] = np.full((len(x), len(ix)), np.nan)
    for j in range(len(ix)):
        ok = (p.fields[:, :2, j] > 0).all(axis=(1, 2))
        if np.any(ok):
            d = moment9.diagnostics(
                p.fields[ok, :, j : j + 1], p.exb[ok, j : j + 1], p.grad_b[j : j + 1]
            )
            for k in ("Te", "Ti", "Gammae", "Gammai"):
                values[k][ok, j] = d[k][:, 0] @ w[j]
    return np.stack([values[k] for k in TRACE], axis=-1)


def initial(x, geo):
    """Compare projected cell means to the smooth input-deck functions at cell centers."""
    x0 = (geo["x"][:-1] + geo["x"][1:]) / 2
    step = (1 + np.tanh(-80 * (x0 - 0.03))) / 2
    theory = np.stack(
        (5e19 * (step + 0.005), 260 * (step + 0.1), 200 * (0.7 + 0.5 * np.tanh(-30 * (x0 - 0.04))))
    )
    if np.any(x[:2] <= 0):
        raise ValueError("Bad initial density")
    # No drift is needed to reconstruct the initial temperatures and flows.
    zeros = np.zeros((1, GRID[0], GRID[1] * GRID[2]))
    d = moment9.diagnostics(x.reshape(1, 9, GRID[0], -1), zeros, zeros[0])
    profiles = np.stack([d[k].mean(axis=(0, 2)) for k in ("ne", "Te", "Ti")])
    return {
        "deck": theory,
        "initial": profiles,
        "initial_u_max": np.array([np.max(abs(d[k])) for k in ("ue", "ui")]),
        "initial_phi_max": np.max(abs(x[8])),
        "initial_y_rms_max": x.astype("f8").std(axis=2).max(axis=(1, 2)),
    }


def reference_data(run, end, geo, starts, scale):
    x = run.fields[: end + 1]
    z = scale.apply(x[499:501], 1)
    out = dict(
        sid=run.case.sid,
        marker=run.marker_sha256,
        frame=run.frame[: end + 1],
        time_s=run.time_s[: end + 1],
        revision=run.revision[: end + 1],
        metrics=np.array(METRICS),
        channels=np.array(TRACE),
        cells=INTERIOR,
        truth_trace=trace(x, geo),
        truth_step500=np.mean((z[1].astype("f8") - z[0]) ** 2),
        **initial(x[0], geo),
    )
    for label, sl in (("A", A), ("B", B)):
        for k, v in profile(x[sl], geo).items():
            out[f"{label}_{k}"] = v
    for start, frames in starts.items():
        out[start + "_input"] = profile(x[list(frames)], geo, history=True)["values"]
    return out


def evaluate(record, out, geo, scale, rules):
    start = record["start"]
    first = record["origin"] + 1
    bad = record["failure"]
    n = len(record["frame"]) - int(bool(bad))
    last = first + n - 1
    z = record["standardized"][:n]
    ix, iz = reference.midplane(geo["x"], geo["z"])
    traces, grid, mid = [], [], []

    def physical(a):
        return a * scale.std[:, None, None, None] + scale.mean[:, None, None, None]

    for i in range(0, n, 40):
        x = physical(z[i : i + 40])
        invalid = moment9.nonpositive(x)
        grid.append(invalid.sum(axis=(2, 3, 4)))
        mid.append(np.take(invalid[..., iz], ix, axis=2).sum(axis=-1))
        traces.append(trace(x, geo))
    out[start + "_trace"] = np.concatenate(traces) if n else np.empty((0, len(ix), len(TRACE)))
    out[start + "_grid"] = np.concatenate(grid) if n else np.empty((0, 6), int)
    out[start + "_mid"] = np.concatenate(mid) if n else np.empty((0, 6, len(ix)), int)
    flags = []
    if n and np.any(
        out[start + "_grid"].mean(axis=0) / np.prod(GRID) > rules["grid_fraction_limit"]
    ):
        flags.append("grid")
    if not bad and last >= B.stop - 1:
        sl = slice(B.start - first, B.stop - first)
        for k, v in profile(physical(z[sl]), geo).items():
            out[start + "_" + k] = v
        if np.any(out[start + "_mid"][sl].sum(axis=(0, 2)) > rules["plane_count_limit"]):
            flags.append("midplane")
        if np.any(
            out[start + "_grid"][sl].mean(axis=0) / np.prod(GRID) > rules["grid_fraction_limit"]
        ):
            flags.append("window_grid")
    if last >= 500:
        out[start + "_step500"] = np.mean((z[500 - first].astype("f8") - z[499 - first]) ** 2)
    return {
        "first": int(first),
        "last": int(last),
        "failure": bad,
        "failed_lead": record["failed_lead"],
        "steps": len(record["frame"]),
        "violations": flags,
    }
