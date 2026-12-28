"""Execute a single E10-SEP-C H100 panel with one eight-process frame-505 barrier."""

import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from forecast.exports import digest
from freerun import twins

from . import sep_h100 as h
from . import sep_phase as phase
from .sep_h100 import need


def resident(devices, pids):
    assigned = h.placement(devices)
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).splitlines()
    actual = [tuple(x.strip() for x in r.split(",")) for r in rows]
    need(
        len(actual) == 8 and set(actual) == {(str(pids[k]), assigned[k]) for k in h.KEYS},
        "Unverified CUDA processes",
    )
    proof = {k: {"pid": pids[k], "device": assigned[k]} for k in h.KEYS}
    h.verify_placement(devices, proof)
    return proof


def branch(binary, base, plan, ref, key, device, pub, gate, guard, note):
    d = base / key
    d.mkdir(mode=0o700)
    side = key[:2]
    sid = h.SIDES[side]
    copies = plan["data"][side]["bases"]
    for sp, q in copies.items():
        source = base / "bases" / (side + "-" + sp + ".bin")
        need(digest(source) == q["sha256"], "Changed distribution")
        dest = d / q["key"]
        with source.open("rb") as src, dest.open("xb") as out:
            shutil.copyfileobj(src, out, 4 << 20)
        dest.chmod(0o400)
        need(digest(dest) == q["sha256"], "Restart copy")
    with (d / "targets.txt").open("x") as f:
        f.writelines(f"{t:.17g}\n" for t in ref["times"])
    cmd = [str(binary.resolve()), "-g", "-r", "505", "-o", phase.options(sid)]
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": device,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    records = []
    clock = h.Clock(ref["times"])
    guard()
    start = time.monotonic()
    with (
        (d / "solver.log").open("x") as stream,
        subprocess.Popen(
            cmd,
            cwd=d,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE,
            text=True,
            bufsize=1,
        ) as proc,
    ):
        try:
            for line in proc.stdout:
                stream.write(line)
                r = clock.event(line)
                if line.startswith("TWIN step "):
                    if clock.steps % 25 == 0:
                        stream.flush()
                        guard()
                    if clock.steps == 1 or clock.steps % 250 == 0:
                        note(
                            key,
                            "step",
                            clock.steps,
                            "us",
                            round(1e6 * (clock.now - ref["times"][0]), 4),
                            "elapsed",
                            round(time.monotonic() - start, 2),
                        )
                if r is None:
                    continue
                stream.flush()
                guard()
                j = r["lead"]
                dg = twins.diagnostics(d, sid, r["frame"], r["time_s"])
                r.update(wall_s=time.monotonic() - start, **h.diagnostics(key, j, dg, ref))
                prefix = d / f"{j:02}.log"
                with (d / "solver.log").open("rb") as src, prefix.open("xb") as out:
                    shutil.copyfileobj(src, out)
                path = d / f"{j:02}.npz"
                with path.open("xb") as out:
                    np.savez(out, dg=dg, info=json.dumps(r, allow_nan=False), sid=sid, branch=key)
                with np.load(path, allow_pickle=False) as rec:
                    np.testing.assert_array_equal(rec["dg"], dg)
                pub.send(prefix)
                pub.send(path)
                records.append(r)
                note(
                    key,
                    "verified",
                    j,
                    "steps",
                    clock.steps,
                    "elapsed",
                    round(time.monotonic() - start, 2),
                )
                if not j:
                    gate(key, proc.pid, r)
                guard()
                proc.stdin.write(f"{r['frame']}\n")
                proc.stdin.flush()
            need(
                proc.wait(timeout=45) == 0 and len(records) == h.LEADS and clock.steps > 0,
                "Incomplete trajectory " + key,
            )
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
    for q in copies.values():
        need(digest(d / q["key"]) == q["sha256"], "Restart changed")
    pub.send(d / "solver.log")
    return records


def panel(binaries, base, plan, refs, devices, pub, guard, note):
    pids, origins, proof = {}, {}, {}
    assigned = h.placement(devices)
    mutex = threading.Lock()
    failed = threading.Event()

    def check():
        guard()
        need(not failed.is_set(), "Another lane failed")

    def commit():
        check()
        proof.update(resident(devices, pids))
        pub.save("gate.json", {"placement": proof, "origins": origins})
        note("eight live origins and placements verified off-host; releasing barrier")

    barrier = threading.Barrier(len(h.KEYS), action=commit, timeout=900)

    def gate(key, pid, r):
        with mutex:
            need(key not in pids, "Duplicate lane")
            pids[key] = pid
            origins[key] = r
        barrier.wait()

    def run(key):
        try:
            return branch(
                binaries[key[3]],
                base,
                plan,
                refs[key[:2]],
                key,
                assigned[key],
                pub,
                gate,
                check,
                note,
            )
        except BaseException as e:
            failed.set()
            barrier.abort()
            note("lane failed", key, type(e).__name__)
            raise

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {k: pool.submit(run, k) for k in h.KEYS}
        results = {k: f.result() for k, f in futures.items()}
    return results, proof
