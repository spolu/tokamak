"""Join a replay to its origin, never to a later or easier target."""

import numpy as np
from e0 import reference

from forecast.exports import cohort

from .diagnostics import compare, horizon, plane, validity
from .inputs import STEPS, endpoints, origin
from .runner import stop_reason


def unpack(record, run, name):
    start = origin(run.frame, run.time_s, run.revision)
    z = record["standardized"]
    n = len(z)
    sl = slice(start + 1, start + 1 + n)
    if (
        run.case not in cohort("validation")
        or str(record["checkpoint"]) != name
        or str(record["sha256"]) != endpoints()[name]["sha256"]
        or str(record["sid"]) != run.case.sid
        or str(record["marker"]) != run.marker_sha256
        or record["origin"] != run.frame[start]
        or record["origin_s"] != run.time_s[start]
        or not 1 <= n <= STEPS
        or z.dtype != np.float32
        or z.shape != run.fields[sl].shape
        or not np.array_equal(record["frame"], run.frame[sl])
        or not np.array_equal(record["time_s"], run.time_s[sl])
    ):
        raise ValueError("Replay alignment or identity changed")
    reason = str(record["failure"])
    if reason not in ("", "runaway", "nonfinite") or record["failed_lead"] != (n if reason else 0):
        raise ValueError("Bad failure record")
    if not reason and n != STEPS:
        raise ValueError("Missing predictions")
    if stop_reason(z[-1]) != reason or any(stop_reason(x) for x in z[:-1]):
        raise ValueError("Inconsistent numerical failure")
    return z, reason


def baseline(run, geometry, rules):
    """One verified A/B reference per run; reuse the B cut across checkpoints."""
    origin(run.frame, run.time_s, run.revision)
    a = plane(run.fields[-2 * STEPS : -STEPS], geometry)
    b = plane(run.fields[-STEPS:], geometry)
    return {"marker": run.marker_sha256, "target": b, "pair": compare(a, b, rules["thresholds"])}


def score(record, run, name, geometry, scales, rules, base):
    """Keep every failure in the panel, including undefined midplane divisions."""
    if base["marker"] != run.marker_sha256:
        raise ValueError("Wrong baseline")
    z, reason = unpack(record, run, name)
    out = {
        "checkpoint": name,
        "sid": run.case.sid,
        "failures": [],
        "pair": None,
        "forecast": None,
        "validity": None,
    }
    if reason:
        out["failures"].append(reason)
        out["failed_lead"] = len(z)
        out["nonfinite_by_field"] = (~np.isfinite(z[-1])).sum(axis=(1, 2, 3)).tolist()
        z = z[:-1]
        if not len(z):
            return out
    scale = scales.fields
    fields = z * scale.std[:, None, None, None] + scale.mean[:, None, None, None]
    ix, iz = reference.midplane(geometry["x"], geometry["z"])
    state = validity(fields, ix, iz)
    out["validity"] = state
    out["forecast"] = horizon(
        run.fields[-STEPS - 1], run.fields[-STEPS:][: len(z)], fields, scale.std
    )
    if reason:
        return out
    if np.any(np.asarray(state["fraction"]) > rules["grid_fraction_limit"]):
        out["failures"].append("grid")
    if np.any(np.asarray(state["plane_counts"]) > rules["plane_count_limit"]):
        out["failures"].append("midplane")
    if any(state["plane_counts"][:2]):
        out["failures"].append("undefined_density_ratio")
        return out
    try:
        out["pair"] = compare(plane(fields, geometry), base["target"], rules["thresholds"])
    except FloatingPointError:
        out["failures"].append("nonfinite_diagnostic")
    return out
