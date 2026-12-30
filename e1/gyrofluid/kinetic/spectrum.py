"""Offline cold-start panel. Inputs are normalized native cell means, not DG slopes."""

import numpy as np

from gyrofluid import onset, seed

from .panel import PANEL, TAGS

EXPECTED = {"00194": 11, "00222": 7}
FRAMES = range(1, 9)


def _measure(field):
    # Equal cell weights. Each k contributes to domain mean square, Nyquist once.
    p = onset.power(field[None])[0]
    modes = p.mean(axis=(0, 2))
    variance = p.sum(axis=1)
    radial = p.sum(axis=(1, 2))
    total = radial.sum()
    peak = int(modes.argmax())
    info = {
        "rms": np.sqrt(variance.mean()),
        "inner_rms": np.sqrt(variance[:2].mean()),
        "inner_share": radial[:2].sum() / total if total else None,
        "seam_share": seed.location(field)["seam"],
        "mode": peak + 1 if total else None,
        "mode_share": modes[peak] / modes.sum() if total else None,
        **{f"power_k{k}": modes[k - 1] if k <= len(modes) else None for k in (7, 11, 14, 22)},
    }
    return info, modes


def _crossings(key, trace):
    for field in ("ne", "ni"):
        rows = [r for r in trace if r["field"] == field]
        native = [r for r in rows if r["tag"] in FRAMES]
        for sampling, observations in (("native", native), ("all", rows)):
            for region, metric in (("domain", "rms"), ("inner", "inner_rms")):
                for threshold in (1e-4, 0.01):
                    hit = next((r for r in observations if r[metric] > threshold), {})
                    yield {
                        **key,
                        "field": field,
                        "sampling": sampling,
                        "region": region,
                        "threshold": threshold,
                        "tag": hit.get("tag"),
                        "us": hit.get("us"),
                        "rms": hit.get(metric),
                    }


def _onset(key, trace, complete):
    # Only the first qualifying native frame counts, even if a later one matches better.
    hit = next(
        (r for r in trace if r["field"] == "ne" and r["tag"] in FRAMES and r["rms"] > 1e-4),
        {},
    )
    expected = EXPECTED[key["run"]]
    gate = None
    if key["arm"] == "base" and complete:
        gate = int(hit.get("mode") == expected and hit["inner_share"] > 0.5)
    return {
        **key,
        "complete": int(complete),
        "last_tag": trace[-1]["tag"] if trace else None,
        "expected_k": expected,
        **{k: hit.get(k) for k in ("tag", "us", "rms", "inner_share", "mode", "mode_share")},
        "base_gate": gate,
    }


def score(samples, *, success=None):
    """Score all eight lanes, including empty prefixes. Caller verifies G0 and clocks.

    Trace and spectrum cover all tags. Native crossings exclude startup probes;
    all-sample crossings include them. Missing observations and undefined shares
    are blank. No peak classification for partial lanes or without both bases.
    """
    # A full set of files alone cannot override a failed terminal status.
    if success is None:
        success = dict.fromkeys(PANEL, True)
    if set(samples) != set(PANEL) or set(success) != set(PANEL):
        raise ValueError("Wrong kinetic panel")
    tables = {"trace": [], "spectrum": [], "crossing": [], "onset": []}
    for sid, arm in PANEL:
        ny = 48 if arm == "y48" else 24
        key = {"run": sid, "arm": arm, "ny": ny}
        lane = samples[sid, arm]
        if tuple(tag for tag, _, _ in lane) != TAGS[: len(lane)]:
            raise ValueError("Not a startup prefix")
        trace = []
        for tag, clock_s, a in lane:
            if a.shape != (9, 36, ny, 16) or a.dtype != np.float64 or not np.isfinite(a).all():
                raise ValueError("Wrong native cell means")
            for i, field in ((0, "ne"), (1, "ni"), (8, "phi")):
                point = {**key, "tag": tag, "us": clock_s * 1e6, "field": field}
                info, modes = _measure(a[i])
                trace.append(point | info)
                tables["spectrum"].extend(
                    {**point, "k": k, "power": power} for k, power in enumerate(modes, 1)
                )
        tables["trace"].extend(trace)
        tables["crossing"].extend(_crossings(key, trace))
        tables["onset"].append(_onset(key, trace, success[sid, arm] and len(lane) == len(TAGS)))

    gate = all(r["base_gate"] for r in tables["onset"] if r["arm"] == "base")
    for row in tables["onset"]:
        row["joint_gate"] = int(gate)
        row["y48_peak"] = None
        if gate and row["complete"] and row["arm"] == "y48" and row["mode"] is not None:
            k = row["expected_k"]
            row["y48_peak"] = {k: "fixed", 2 * k: "grid-relative"}.get(row["mode"], "other")
    return {name: rows for name, rows in tables.items() if rows}
