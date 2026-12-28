"""Replay X1 receipts, adaptive clocks, native source and field gates from saved arrays."""

import json
from pathlib import Path

import numpy as np
from forecast.exports import digest
from freerun import twins

from . import c8_x1 as x
from . import c8_x1_run as run
from .c8_x1 import need


def references(folder, plan):
    need(tuple(plan["arms"]) == x.KEYS and plan["solver"] == twins.REVISION, "Panel identity")
    refs = {}
    for side, sid in x.SID.items():
        path = folder / (side + ".npz")
        need(digest(path) == plan["references"][side], "Reference digest")
        with np.load(path, allow_pickle=False) as rec:
            ref = dict(rec)
        spec = plan["data"][side]
        need(spec["sid"] == sid and str(ref["side"]) == side, "Shape mismatch")
        np.testing.assert_array_equal(spec["times"], ref["times"])
        refs[side] = ref
    return refs


def compare(actual, expected):
    if isinstance(expected, dict):
        need(actual.keys() == expected.keys(), "Changed audit schema")
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, str | int):
        need(actual == expected, "Changed metadata")
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-14, equal_nan=False)


def observation(folder, key, tag, ref, controls):
    base = folder / key
    log = (base / (tag + ".log")).read_bytes()
    count = 2 if tag == "target" else 1
    if count == 2:
        need(log.startswith((base / "origin.log").read_bytes()), "Solver log discontinuity")
    need(log.endswith(b"\n"), "Incomplete solver line")
    records = run.verify_clock(log.decode().splitlines(), ref["times"], count)
    dg, src, row = run.read_observation(base / (tag + ".npz"))
    need(row["wall_s"] > 0 and np.isfinite(row["wall_s"]), "Invalid elapsed clock")
    need(row == {**records[-1], "key": key, "tag": tag, "wall_s": row["wall_s"]}, "Clock mismatch")
    need(dg.dtype == src.dtype == np.dtype("<f8"), "Native precision")
    if count == 1:
        metrics = run.initialize(key, dg, src, ref, controls)
    else:
        metrics = x.inspect(dg, src, ref)
    return {**row, "metrics": metrics}


def verify(folder: Path, refs, preflight_only=False):
    gate = json.loads((folder / "gate.json").read_bytes())
    need(set(gate) == set(x.KEYS), "Missing preflight")
    controls = {s: [] for s in x.SID}
    for key in x.KEYS:
        side = key[:2]
        compare(observation(folder, key, "check", refs[side], controls[side]), gate[key])
    if preflight_only:
        return gate
    report = json.loads((folder / "report.json").read_bytes())
    need(report["job"] == "panel" and report["status"] == "complete", "Incomplete panel")
    rows = report["records"]
    need(set(rows) == set(x.KEYS), "Missing continuation")
    for key in x.KEYS:
        side = key[:2]
        initial, target = rows[key]
        for tag, record in zip(run.OBS[1:], (initial, target), strict=True):
            compare(observation(folder, key, tag, refs[side], controls[side]), record)
        need(initial["wall_s"] < target["wall_s"], "Non-monotone wall clock")
    return gate, rows
