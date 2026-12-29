"""One 2 ms inference per non-pilot coordinate. The only Gkeyll field read is a new G₀."""

import hashlib
import json
import time
from functools import cache

import numpy as np

import shaping_native as native
import shaping_pilot as pilot
from forecast import data, exports
from forecast.e5_inputs import require
from shaping_grid import pending

WEIGHTS = pilot.WEIGHTS
WORLD = 8
STEPS = 1000


@cache
def roster():
    return {c.sid: c for c in pending()}


def lane(rank):
    require(type(rank) is int and rank in range(WORLD), "GPU rank")
    return pending()[rank::WORLD]


def inputs(folder, rows):
    require(set(rows) == set(roster()) and len(rows) == 800, "Dense coverage")
    scales, identity = pilot.inputs(folder, json.loads((folder / "pilot.json").read_bytes()))
    ids = {}
    for c in pending():
        r = rows[c.sid]
        require(
            r["shape"] == c.shape
            and r["controls"] == list(c.controls)
            and r["kind"] == c.kind
            and c.kind != "pilot",
            "Unexpected coordinate",
        )
        require(
            len(r["file"]) == 64 and ids.setdefault(c.shape, r["file"]) == r["file"],
            "Shape mismatch",
        )
    require(len(ids) == len(set(ids.values())) == 203, "Initializer coverage")
    return scales, identity


def load(folder, case, row):
    require(
        roster().get(case.sid) == case
        and tuple(row["controls"]) == case.controls
        and row["shape"] == case.shape
        and row["kind"] == case.kind,
        "Point identity",
    )
    path = folder / (case.shape + ".npz")
    require(exports.digest(path) == row["file"], "Native digest")
    with np.load(path, allow_pickle=False) as archive:
        require(
            str(archive["shape"]) == case.shape
            and str(archive["revision"]) == native.REV
            and tuple(archive["controls"]) == (*case.controls[:2], 1.0),
            "Miller geometry identity",
        )
        z = archive["initial"]
        geo = {k: archive[k] for k in (*data.STATIC, "x", "y", "z")}
    native.validate(z, geo)
    require(hashlib.sha256(z.tobytes()).hexdigest() == row["initial"], "G0 digest")
    return z, data.geometry(path), np.asarray(case.controls, dtype=np.float64)


def estimate(seconds, remaining):
    times = np.asarray(seconds)
    require(times.shape == (8,) and np.all(np.isfinite(times) & (times > 0)), "Timing panel")
    rate = 64 / float(times.max())
    reserve = 1.30 * STEPS * max(len(lane(rank)) for rank in range(WORLD)) / rate + 1500
    require(reserve < remaining, "Not enough protected time for all 800")
    return {"slowest_steps_s": rate, "reserved_s": reserve}


def run_one(net, scales, folder, case, row, dest, guard):
    guard()
    start = time.monotonic()
    raw = load(folder, case, row)
    z, reason = pilot.rollout(net, scales, raw, STEPS, guard)
    elapsed = time.monotonic() - start
    pred = dest / (case.sid + ".npy")
    with pred.open("xb") as f:
        np.save(f, z, allow_pickle=False)
    trace = exports.digest(pred)
    with np.load(folder / (case.shape + ".npz"), allow_pickle=False) as g:
        info = pilot.measurements(z, reason, scales.fields, dict(g), STEPS, guard)
    # This is an age slice, not a match to a reference outcome.
    fixed = {k: v for k, v in info.items() if not k.startswith(("matched", "previous"))}
    stats = dest / (case.sid + ".npz")
    with stats.open("xb") as f:
        np.savez(
            f,
            **fixed,
            sid=case.sid,
            endpoint=STEPS,
            checkpoint=WEIGHTS,
            prediction=trace,
            initial=row["initial"],
            geometry=row["file"],
            shape=case.shape,
            controls=case.controls,
            kind=case.kind,
            elapsed=elapsed,
        )
    return pred, stats
