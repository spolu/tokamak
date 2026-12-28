"""Verify X2 native gates, 17-frame logs and device receipts after off-host readback."""

import json

import numpy as np
from forecast.exports import digest

from . import c8_x1 as x
from . import c8_x1_check as audit
from . import c8_x1_run as prior
from . import c8_x2 as two
from .c8_x1 import need


def references(folder, plan):
    refs = {}
    for side in x.SID:
        file = folder / (side + ".npz")
        need(digest(file) == plan["references"][side], "Reference digest")
        with np.load(file, allow_pickle=False) as rec:
            refs[side] = dict(rec)
    two.verify_refs(plan, refs)
    return refs


def start(folder, key, tag, ref, controls):
    need(tag in ("check", "00"), "Start only")
    base = folder / key
    log = (base / (tag + ".log")).read_bytes()
    need(log.endswith(b"\n"), "Incomplete startup log")
    (clock,) = two.events(log.decode().splitlines(), ref["times"], 1)
    dg, src, row = prior.read_observation(base / (tag + ".npz"))
    record(row, clock, key, tag, 0)
    need(dg.dtype == src.dtype == np.dtype("<f8"), "Precision")
    return {**row, "metrics": two.initialize(key, dg, src, ref, controls)}


def record(row, clock, key, tag, wall):
    need(
        row["wall_s"] > wall
        and np.isfinite(row["wall_s"])
        and row == {**clock, "key": key, "tag": tag, "wall_s": row["wall_s"]},
        "Changed clock record",
    )


def trajectory(base, key, ref, records):
    path = base / key
    log = (path / "16.log").read_bytes()
    need(log.endswith(b"\n") and len(records) == 17, "Incomplete trajectory")
    clocks = two.events(log.decode().splitlines(), ref["times"], 17)
    offset = 0
    wall = 0
    for tag, clock, expected in zip(two.TAGS, clocks, records, strict=True):
        prefix = (path / (tag + ".log")).read_bytes()
        need(
            len(prefix) > offset
            and log.startswith(prefix)
            and prefix.endswith(b"\n")
            and prefix.splitlines()[-1].startswith(b"TWIN frame ")
            and prefix.count(b"TWIN frame ") == int(tag) + 1,
            "Discontinuous solver log",
        )
        offset = len(prefix)
        if tag == "00":
            row = {k: v for k, v in expected.items() if k != "metrics"}
        else:
            dg, src, row = prior.read_observation(path / (tag + ".npz"))
            need(dg.dtype == src.dtype == np.dtype("<f8"), "Precision")
            audit.compare({**row, "metrics": x.inspect(dg, src, ref)}, expected)
        record(row, clock, key, tag, wall)
        wall = row["wall_s"]


def verify(folder, refs, preflight_only=False):
    gate = json.loads((folder / "gate.json").read_bytes())
    need(set(gate) == set(two.KEYS), "Incomplete gate receipt")
    controls = {side: [] for side in x.SID}
    for key in two.KEYS:
        side = key[:2]
        audit.compare(start(folder, key, "check", refs[side], controls[side]), gate[key])
    if preflight_only:
        return gate
    report = json.loads((folder / "report.json").read_bytes())
    runtime = json.loads((folder / "runtime.json").read_bytes())
    need(
        report["status"] == "complete"
        and report["job"] == "panel"
        and runtime["assignment"] == two.placement(runtime["devices"]),
        "Panel incomplete",
    )
    two.verify_placement(runtime["devices"], report["placement"])
    records = report["records"]
    need(set(records) == set(two.KEYS), "Missing branch")
    for key in two.KEYS:
        side = key[:2]
        audit.compare(start(folder, key, "00", refs[side], controls[side]), records[key][0])
        trajectory(folder, key, refs[side], records[key])
    return gate, records
