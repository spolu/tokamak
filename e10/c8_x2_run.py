"""X2 stock Gkeyll runner. Durably verify every interval before the next update."""

import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from forecast.exports import digest
from freerun import continuation, twins

from . import c8_x1 as x
from . import c8_x2 as two
from . import c8_x2_check as audit
from .c8_x1 import need
from .c8_x1_run import read_observation


def branch(binary, dest, key, timed, files, ref, device, publish, gate, guard, note):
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
    need(times.shape == (17,) and (np.abs(np.diff(times) - 2e-6) < 2e-7).all(), "Targets")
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
            env=os.environ | {"CUDA_VISIBLE_DEVICES": device, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
        ) as proc,
    ):
        try:
            for line in proc.stdout:
                stream.write(line)
                lead = len(records)
                if line.startswith("TWIN step "):
                    need(
                        timed and 1 <= lead <= 16 and n < two.STEPS,
                        "Update before gate or after target",
                    )
                    n += 1
                    current, capped = continuation.verify_step(line, n, current, times[lead])
                    caps += int(capped)
                    if n % 25 == 0:
                        guard()
                        stream.flush()
                    if n == 1 or n % 250 == 0:
                        note(key, "step", n, "advanced us", round(1e6 * (current - times[0]), 5))
                elif line.startswith("TWIN frame "):
                    guard()
                    need(lead <= 16 * int(timed) and current == times[lead], "Unexpected frame")
                    frame = 505 + lead
                    clock = continuation.verify_frame(line, frame, current, n)
                    tag = two.TAGS[lead] if timed else "check"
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
                        metrics = gate(key, proc.pid)
                    else:
                        metrics = x.inspect(dg, src, ref)
                    records.append({**entry, "metrics": metrics})
                    note(key, tag, "verified", "steps", n, "elapsed", round(entry["wall_s"], 1))
                    guard()
                    proc.stdin.write(str(frame if timed else 0) + "\n")
                    proc.stdin.flush()
            need(
                proc.wait(timeout=45) == 0 and len(records) == 1 + 16 * int(timed),
                "Incomplete solver",
            )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=45)
    for leaf, (_, expected) in files.items():
        need(digest(folder / leaf) == expected, "Modified restart")
    return records


def panel(binary, base, plan, refs, devices, pub, guard, note):
    two.verify_refs(plan, refs)
    assigned = two.placement(devices)
    controls = {side: [] for side in x.SID}
    selected = {}
    for key in two.KEYS:
        guard()
        selected[key] = two.selection(base, key, plan["data"][key[:2]])
        (base / key).mkdir(exist_ok=False)
    proof = {"check": {}, "live": {}}
    failed = threading.Event()

    def safe():
        guard()
        need(not failed.is_set(), "Another branch failed")

    def submit(pool, wave, timed):
        phase = "live" if timed else "check"
        tag = "00" if timed else "check"
        pids = {}
        checked = {}

        def confirm():
            safe()
            current = two.resident(wave, pids, assigned, proof[phase] if timed else {})
            for key in wave:
                side = key[:2]
                row = audit.start(base, key, tag, refs[side], controls[side])
                checked[key] = row["metrics"]
            proof[phase].update(current)
            safe()

        barrier = threading.Barrier(len(wave), action=confirm, timeout=450)

        def gate(key, pid):
            pids[key] = pid
            barrier.wait()
            return checked[key]

        def work(key):
            try:
                return branch(
                    binary,
                    base / key,
                    key,
                    timed,
                    selected[key],
                    refs[key[:2]],
                    assigned[key],
                    pub.send,
                    gate,
                    safe,
                    note,
                )
            except BaseException:
                failed.set()
                barrier.abort()
                raise

        return {key: pool.submit(work, key) for key in wave}

    with ThreadPoolExecutor(max_workers=8) as pool:
        checks = {}
        for wave in (two.FIRST, two.SECOND):
            futures = submit(pool, wave, False)
            for key, future in futures.items():
                (row,) = future.result()
                need(row["steps"] == row["rhs"] == 0, "Update in preflight")
                checks[key] = row
        need(
            tuple(checks) == two.KEYS and set(proof["check"]) == set(two.KEYS),
            "Incomplete preflight",
        )
        pub.save("gate.json", checks)
        safe()
        note("all 12 zero-update initializations verified")
        first = submit(pool, two.FIRST, True)
        rows = {}
        for key in two.FIRST[:4]:
            rows[key] = first[key].result()
            need(len(rows[key]) == 17, "Lane not finished")
        safe()
        note("first four GPU lanes finished; enabling second wave")
        second = submit(pool, two.SECOND, True)
        for key in two.FIRST[4:]:
            rows[key] = first[key].result()
        for key in two.SECOND:
            rows[key] = second[key].result()
    need(tuple(rows) == two.KEYS and all(len(r) == 17 for r in rows.values()), "Partial panel")
    two.verify_placement(devices, proof)
    return rows, proof
