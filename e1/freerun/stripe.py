"""Descriptive patch-failure diagnostic. No deletion, clamping or eligibility changes."""

import numpy as np


def columns(fields):
    """Native density means [frame,species,radius] and nonpositive counts."""
    if fields.ndim != 5 or fields.shape[1:] != (9, 36, 24, 16):
        raise ValueError("Unexpected trajectory layout")
    n = fields[:, :2].astype(np.float64, copy=False)
    if not np.isfinite(n).all():
        raise ValueError("Only finite prefixes")
    m = n[..., 8]
    return {
        "mid": m.mean(axis=3),
        "grid": n.mean(axis=(3, 4)),
        "mid_bad": (m <= 0).sum(axis=3),
        "grid_bad": (n <= 0).sum(axis=(3, 4)),
    }


def census(n):
    """Compare every possible pair, including odd starts. Never divide by bad shoulders."""
    if n.shape != (100, 36) or not np.isfinite(n).all():
        raise ValueError("Expected a complete 100-frame window")
    profile = n.mean(axis=0)
    denom = profile[:-3] + profile[3:]
    if (denom <= 0).any():
        return {
            "status": "nonpositive_shoulders",
            "starts": (1 + np.flatnonzero(denom <= 0)).tolist(),
        }
    ratio = (profile[1:-2] + profile[2:-1]) / denom
    low = float(ratio.min())
    return {
        "status": "ok",
        "minimum": low,
        "starts": (1 + np.flatnonzero(ratio == low)).tolist(),
        "below_half": low < 0.5,
        "r22": float(ratio[21]),
    }


def diagnostic(truth, records, scale):
    result = {}
    aux = {}
    for name in ("cold", "warm"):
        rec = records[name]
        count = len(rec["frame"]) - int(bool(rec["failure"]))
        prefix = rec["standardized"][:count]
        # Bound host memory. No post-stop measurement or reference substitution.
        parts = []
        for i in range(0, count, 32):
            a = (
                prefix[i : i + 32] * scale.std[:, None, None, None]
                + scale.mean[:, None, None, None]
            )
            parts.append(columns(a))
        for key in ("grid", "mid", "grid_bad", "mid_bad"):
            aux[f"stripe_{name}_{key}"] = (
                np.concatenate([v[key] for v in parts]) if parts else np.empty((0, 2, 36))
            )
        for window, end in (
            [("age", 499), ("tail", len(truth) - 1)]
            if name == "cold"
            else [("warm", len(truth) - 1)]
        ):
            stop = end - int(rec["origin"])
            if stop < 100:
                raise ValueError("Window start")
            pred = aux[f"stripe_{name}_mid"]
            ref = columns(truth[end - 99 : end + 1])["mid"]
            result[window] = {
                "reference": census(ref[:, 1]),
                "model": census(pred[stop - 100 : stop, 1])
                if count >= stop
                else {"status": "incomplete"},
            }
    return result, aux
