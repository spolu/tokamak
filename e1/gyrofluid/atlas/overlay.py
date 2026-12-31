"""Paired windows only. No temporal interpolation, zero fills or unmatched overlays."""

import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs
from gyrofluid.atlas import profiles, run
from gyrofluid.kinetic.measure import SCALES
from gyrofluid.spatial import score


def plane(cuts):
    """Unpack normalized conserved means and three z samples of the model potential."""
    score.require(
        cuts.shape in ((1, 36, 24, 11), (100, 36, 24, 11)) and np.isfinite(cuts).all(),
        "incomplete midplane",
    )
    out = np.full((len(cuts), 9, 36, 24, 16), np.nan)
    for s in (0, 1):
        n, m, h, p = np.moveaxis(cuts[..., 4 * s : 4 * s + 4], -1, 0)
        out[:, s, :, :, 8] = n
        out[:, s + 2, :, :, 8] = m
        out[:, s + 4, :, :, 8] = 2 * (h - p)
        out[:, s + 6, :, :, 8] = 2 * p
    out[:, 8, :, :, 7:10] = cuts[..., 8:]
    out *= SCALES[None, :, None, None, None]
    return out


def endpoint(folder):
    """Sample an independently archived full endpoint instead of the worker's compact cut."""
    inputs.guard(folder)
    phi = score.phi(folder / "potential.f64", 24)
    fields = score.fields(folder / "final.f64", 24, 4, phi)
    return fields[..., 0] * SCALES[:, None, None, None]


def window(label, times, source, model, geometry, physical):
    size = len(times)
    score.require(
        size in (1, 100)
        and model.shape == source.shape == (size, 9, 36, 24, 16)
        and np.isfinite(times).all()
        and np.all(np.diff(times) > 0),
        "matched span",
    )
    a, b = (profiles.reduce(f, geometry) for f in (source, model))
    return {
        "kind": "snapshot" if size == 1 else "mean",
        "label": label,
        "first_us": float(times[0] * 1.0e6),
        "last_us": float(times[-1] * 1.0e6),
        "physical": bool(physical),
        "ref": a["profile"],
        "model": b["profile"],
        "bad_ref": a["bad"],
        "bad_model": b["bad"],
    }


def restart(folder, job, snaps, geometry):
    """One exact replay clock: never substitute the archived near-neighbour."""
    sid, arm, index, _ = job
    t, dg = snaps[index]
    f = endpoint(folder / f"{sid}_24_{index - 1}_{arm}_4_1000")
    native = dg[..., 0] * SCALES[:, None, None, None]
    ok = not (sid == "00222" and arm == "radial")
    return window("Replay endpoint", [t], native[None], f[None], geometry, ok)


def spans(first, last, end):
    """Paired single frames plus 100-frame windows anchored on the reference end."""
    score.require(1 <= first <= end <= last, "window range")
    means = {j for j in range(last, first + 99, -100) if j <= end}
    # Include the last available complete diagnostic window on early termination.
    if end - first >= 100 and end < last:
        means.add(end)
    for j in range(first + 1, end + 1):
        yield (j, j, "Frame " + str(j))
        if j in means:
            tag = {last: "Terminal mean", last - 100: "Previous mean"}.get(j, "Earlier mean")
            yield (j - 99, j, tag)


def html(root, lanes, template):
    inputs.guard(root, template)
    score.require({(j[0], j[1]) for j in run.PANEL} == set(lanes), "missing disposition")
    cases = profiles.archive(root)
    for c in cases:
        key = c["id"]
        if (key, "radial") in lanes:
            c["lanes"] = {arm: lanes[key, arm] for arm in ("radial", "cold")}
    payload = {"x": profiles.X, "metrics": profiles.METRICS, "cases": cases}
    text = Path(template).read_text()
    score.require(text.count("__ATLAS_DATA__") == 1, "viewer template")
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return text.replace("__ATLAS_DATA__", body.replace("<", "\\u003c"))
