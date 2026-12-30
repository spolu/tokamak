"""Verify private CPU-cross-built Gkeyll panel outputs, then export only aggregate tables."""

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from forecast import data

from .. import inputs, response, start
from . import execute, measure, panel, spectrum
from .panel import require


def read_checked(path, expected, limit):
    inputs.guard(path)
    require(not path.is_symlink() and path.stat().st_size <= limit, "invalid panel object")
    raw = path.read_bytes()
    require(execute.digest(raw) == expected, "unverified panel object")
    return raw


def decode_packet(raw, tag, clock, ny):
    """No extraction. Accept exactly the nine canonical p1 diagnostics once each."""
    require((*data.FIELDS[:-1], "field") == panel.FIELDS, "field layout changed")
    size = 36 * ny * 16 * 8 * 8
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as ar:
        entries = ar.getmembers()
        require(
            [entry.name for entry in entries] == panel.names(tag)
            and all(m.isfile() and size < m.size <= size + 65536 for m in entries),
            "bad native packet",
        )
        fields = measure.unpack(lambda name: ar.extractfile(name).read(), tag, clock, ny)
    return fields


def trajectory(folder, key, rec, initial):
    sid, arm = key
    ny = 48 if arm == "y48" else 24
    log = read_checked(folder / "solver.log", rec["log"], 32 * 2**20)
    clock = panel.Clock(sid, arm)
    for line in log.splitlines(keepends=True):
        if line.endswith(b"\n"):
            clock.event(line.decode())
    records = rec["samples"]
    require(
        rec["steps"] == clock.steps
        and rec["last_s"] == clock.now
        and [(r["tag"], r["time_s"]) for r in records] == clock.samples[: len(records)],
        "clock or sample mismatch",
    )
    require(rec["resident"] or not records, "unverified GPU trajectory")
    success = (
        rec["exit"] == 0
        and not rec["error"]
        and rec["resident"]
        and len(records) == len(panel.TAGS)
        and clock.complete()
    )
    require(success == rec["complete"], "false completion")
    samples = []
    err = None
    elapsed = 0.0
    for r in records:
        tag, t = r["tag"], r["time_s"]
        require(elapsed <= r["elapsed_s"] <= rec["elapsed_s"], "nonmonotone record time")
        elapsed = r["elapsed_s"]
        raw = read_checked(folder / f"{tag:05}.tar", r["sha256"], 18 * 2**20)
        fields = decode_packet(raw, tag, t, ny)
        if tag == 0:
            err = measure.g0(fields, initial)
        samples.append((tag, t, fields[..., 0].copy()))
    row = {
        "run": sid,
        "arm": arm,
        "complete": int(success),
        "exit": rec["exit"],
        "samples": len(records),
        "last_step": clock.steps,
        "last_us": clock.now * 1e6,
        "elapsed_s": rec["elapsed_s"],
        "max_initial_error": err,
        "first_ns": samples[1][1] * 1e9 if len(samples) > 1 else None,
        "rhs": clock.rhs if success else None,
    }
    return row, samples


def read(root, folder, report_sha256):
    inputs.guard(root, folder, Path(__file__).parent)
    report = json.loads(read_checked(folder / "report.json", report_sha256, 2**20))
    runtime = json.loads(read_checked(folder / "runtime.json", report["runtime"], 2**20))
    require(runtime["sha256"] == panel.PINS, "wrong kinetic solver")
    devices = execute.devices(runtime["gpus"])
    lanes = report["lanes"]
    require(set(lanes) == {panel.lane(*key) for key in panel.PANEL}, "wrong panel")
    refs = {}
    for sid in start.PILOT:
        _, q = start.case_input(root, sid)
        refs[sid] = start.denormalize(q, np.zeros(start.GRID)) / measure.SCALES[:, None, None, None]
    samples, success, pids = {}, {}, set()
    status = []
    expected = {"report.json", "runtime.json"}
    for key, uuid in zip(panel.PANEL, devices, strict=True):
        sid, arm = key
        name = panel.lane(*key)
        rec = lanes[name]
        require(
            rec["device"] == uuid
            and rec["pid"] > 1
            and rec["pid"] not in pids
            and rec["argv"] == panel.command(*key)
            and rec["library"] == panel.library(arm),
            "lane identity, PID, or library changed",
        )
        pids.add(rec["pid"])
        row, samples[key] = trajectory(folder / name, key, rec, refs[sid])
        status.append(row)
        success[key] = bool(row["complete"])
        expected.add(name + "/solver.log")
        expected.update(f"{name}/{tag:05}.tar" for tag, _, _ in samples[key])
    require(
        expected == {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()},
        "unexpected panel files",
    )
    return {"runs": status, **spectrum.score(samples, success=success)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("report_sha256", help="Digest in the independent off-host receipt")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    response.output(args.out, read(args.root, args.folder, args.report_sha256))
