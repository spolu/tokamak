"""Archive scored predictions with the native target clock; never alter model feedback."""

import numpy as np


def scored_window(record, run, mode, step):
    """Align the returned prefix, including a possible offending frame, before taking its tail."""
    n = len(record["frame"])
    start = len(run.frame) - 100 if mode == "warm" else 1
    if mode not in ("warm", "cold") or not 1 <= n <= len(run.frame) - start:
        raise ValueError("Invalid prediction support")
    if (
        record["sid"] != run.case.sid
        or record["marker"] != run.marker_sha256
        or record["origin"] != run.frame[start - 1]
        or record["origin_s"] != run.time_s[start - 1]
        or len(record["standardized"]) != n
        or record["failed_lead"] != (n if record["failure"] else 0)
        or (not record["failure"] and start + n != len(run.frame))
    ):
        raise ValueError("Prediction metadata does not match the run")
    result = {**record, "generated": n, "optimizer_step": step}
    for field in ("frame", "time_s", "revision"):
        target = getattr(run, field)[start : start + n]
        # E3 warm replay omits revision. Recover it by row, never from the archive endpoint.
        if (field in record and not np.array_equal(record[field], target)) or (
            field not in record and (mode, field) != ("warm", "revision")
        ):
            raise ValueError("Prediction clock mismatch")
        result[field] = target[-100:].copy()
    result["standardized"] = record["standardized"][-100:].copy()
    return result
