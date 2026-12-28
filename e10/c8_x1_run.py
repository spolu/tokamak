"""One preflight per input, then one bounded continuation per accepted input. No retries."""

import json
import os
import shutil
import subprocess
import time

import numpy as np
from forecast.exports import digest
from freerun import continuation, twins

from . import c8_x1 as x
from .c8_x1 import need

OBS = ("check", "origin", "target")


def outputs():
    return {"runtime.json", "gate.json", "report.json"} | {
        f"{key}/{name}.{ext}" for key in x.KEYS for name in OBS for ext in ("npz", "log")
    }


def verify_clock(lines, times, count):
    n = caps = lead = 0
    now = times[0]
    records = []
    for line in lines:
        if line.startswith("TWIN step "):
            need(lead == 1 and count == 2 and n < 4000, "Update outside interval")
            n += 1
            now, cap = continuation.verify_step(line, n, now, times[1])
            caps += int(cap)
        elif line.startswith("TWIN frame "):
            need(lead < count and now == times[lead], "Wrong clock endpoint")
            entry = continuation.verify_frame(line, 505 + lead, now, n)
            records.append({**entry, "caps": caps, "time_s": float(now)})
            lead += 1
    need(lead == count and (n > 0) == (count == 2), "Missing observations")
    return records


def selection(base, key, spec):
    """Set up each immutable input once. Hard-link it only within fresh per-process folders."""
    side, arm = key.split("-")
    sp, _ = x.ARMS[arm]
    meta = spec["arms"][arm]
    need(
        spec["sid"] == x.SID[side]
        and meta["side"] == side
        and meta["arm"] == arm[0].upper() + ("+" if arm[1] == "p" else "-"),
        "Input mismatch",
    )
    result = {}
    for name in ("elc", "ion"):
        src = base / "bases" / (side + "-" + name + ".bin")
        data = spec["bases"][name]
        need(
            digest(src) == data["sha256"]
            and data["key"] == f"gkeyll_tcv_miller_scan_{spec['sid']}-{name}_505.gkyl",
            "Source mismatch",
        )
        if name == sp:
            raw = base / "bases" / (key + ".bin")
            x.apply(src, base / "bases" / (key + ".npz"), raw, meta)
            result[data["key"]] = (raw, meta["result"])
        else:
            result[data["key"]] = (src, data["sha256"])
    return result


def read_observation(path):
    with np.load(path, allow_pickle=False) as rec:
        return rec["dg"], rec["source"], json.loads(str(rec["record"]))


def initialize(key, dg, src, ref, controls):
    """Check each source against every prior zero-time observation of this shape."""
    metrics = x.gate(key, dg, src, ref, controls[0] if controls else src)
    for prior in controls[1:]:
        metrics["source_difference"] = max(metrics["source_difference"], x.source_gate(src, prior))
    controls.append(src.copy())
    return metrics


def branch(binary, dest, key, timed, files, ref, controls, publish, guard, note):
    guard()
    name = "live" if timed else "init"
    folder = dest / name
    folder.mkdir(exist_ok=False)
    for leaf, (src, expected) in files.items():
        need(not src.is_symlink() and digest(src) == expected, "Input changed")
        os.link(src, folder / leaf)
    times = ref["times"]
    with (folder / "targets.txt").open("x") as f:
        for value in times:
            print(f"{value:.17g}", file=f)
    sid = x.SID[key[:2]]
    args = [str(binary.resolve()), "-g", "-r", "505", "-o", x.phase.options(sid)]
    need(times.shape == (2,) and 1.8e-6 < times[1] - times[0] < 2.2e-6, "Targets")
    records = []
    current = times[0]
    n = caps = 0
    start = time.monotonic()
    logfile = folder / "solver.log"
    (dest / (name + ".claim")).touch(exist_ok=False)
    guard()
    with (
        logfile.open("x") as stream,
        subprocess.Popen(
            args,
            cwd=folder,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ | {"CUDA_VISIBLE_DEVICES": "0"},
        ) as proc,
    ):
        try:
            for line in proc.stdout:
                stream.write(line)
                lead = len(records)
                if line.startswith("TWIN step "):
                    need(timed and lead == 1 and n < 4000, "Update before gate or after target")
                    n += 1
                    current, capped = continuation.verify_step(line, n, current, times[1])
                    caps += int(capped)
                    if n % 25 == 0:
                        guard()
                        stream.flush()
                    if n == 1 or n % 200 == 0:
                        note(key, "step", n, "advanced us", round(1e6 * (current - times[0]), 5))
                elif line.startswith("TWIN frame "):
                    guard()
                    need(lead <= int(timed) and current == times[lead], "Unexpected frame")
                    frame = 505 + lead
                    clock = continuation.verify_frame(line, frame, current, n)
                    tag = OBS[lead + int(timed)]
                    dg = twins.diagnostics(folder, sid, frame, current)
                    src = x.source_moments(folder, sid, frame, current)
                    stream.flush()
                    log = dest / (tag + ".log")
                    with logfile.open("rb") as before, log.open("xb") as after:
                        shutil.copyfileobj(before, after)
                    entry = {
                        **clock,
                        "caps": caps,
                        "tag": tag,
                        "key": key,
                        "time_s": float(current),
                        "wall_s": time.monotonic() - start,
                    }
                    path = dest / (tag + ".npz")
                    with path.open("xb") as f:
                        np.savez(f, dg=dg, source=src, record=json.dumps(entry, allow_nan=False))
                    # Even a failed check remains available off-host. No update
                    # until both the clock and observation have passed readback.
                    publish(log)
                    publish(path)
                    saved, source, recovered = read_observation(path)
                    np.testing.assert_array_equal(saved, dg)
                    np.testing.assert_array_equal(source, src)
                    need(recovered == entry, "Changed record")
                    if not lead:
                        metrics = initialize(key, dg, src, ref, controls)
                    else:
                        metrics = x.inspect(dg, src, ref)
                    records.append({**entry, "metrics": metrics})
                    note(key, tag, "verified", "steps", n, "elapsed", round(entry["wall_s"], 1))
                    guard()
                    proc.stdin.write(str(frame if timed else 0) + "\n")
                    proc.stdin.flush()
            need(proc.wait(timeout=45) == 0 and len(records) == 1 + int(timed), "Incomplete solver")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=45)
    for leaf, (_, expected) in files.items():
        need(digest(folder / leaf) == expected, "Modified restart")
    return records


def panel(binary, base, plan, refs, pub, guard, note):
    need(tuple(plan["arms"]) == x.KEYS and plan["solver"] == twins.REVISION, "X1 roster")
    controls = {s: [] for s in x.SID}
    checks = {}
    selected = {}
    for key in x.KEYS:
        guard()
        side = key[:2]
        selected[key] = selection(base, key, plan["data"][side])
        dest = base / key
        dest.mkdir(exist_ok=False)
        records = branch(
            binary,
            dest,
            key,
            False,
            selected[key],
            refs[side],
            controls[side],
            pub.send,
            guard,
            note,
        )
        checks[key] = records[0]
    need(
        tuple(checks) == x.KEYS and all(r["steps"] == 0 for r in checks.values()),
        "Incomplete initialization",
    )
    pub.save("gate.json", checks)
    guard()
    note("all 8 initializations verified before first solver step")
    result = {}
    for key in x.KEYS:
        guard()
        side = key[:2]
        result[key] = branch(
            binary,
            base / key,
            key,
            True,
            selected[key],
            refs[side],
            controls[side],
            pub.send,
            guard,
            note,
        )
    return result
