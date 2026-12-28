"""One independent Gkeyll process per GPU; no rank splitting or changes to the X1 loop."""

import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

from freerun import twins

from . import c8_x1 as x
from . import c8_x1_check as audit
from . import c8_x1_run as run
from .c8_x1 import need


def batches(devices):
    n = len(devices)
    need(n in (1, 2, 4, 8) and len(set(devices)) == n, "Device roster")
    return [x.KEYS[i : i + n] for i in range(0, len(x.KEYS), n)]


def placement(devices):
    return {k: d for keys in batches(devices) for k, d in zip(keys, devices, strict=True)}


def resident(base, keys, timed, assigned):
    """Check CUDA process IDs on the allocated devices while ack is withheld."""
    step = "live" if timed else "init"
    pids = {k: int((base / k / step / "solver.pid").read_text()) for k in keys}
    need(len(set(pids.values())) == len(keys) and min(pids.values()) > 1, "Solver PID")
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).splitlines()
    actual = [tuple(s.strip() for s in line.split(",")) for line in lines]
    expected = [(str(pids[k]), assigned[k]) for k in keys]
    need(sorted(actual) == sorted(expected), "GPU assignment mismatch")
    return {k: {"pid": pids[k], "device": assigned[k]} for k in keys}


def verify_placement(devices, proof):
    expected = placement(devices)
    need(set(proof) == {"check", "origin"}, "Device evidence")
    for group in proof.values():
        need(set(group) == set(expected), "Partial device evidence")
        for keys in batches(devices):
            need(len({group[k]["pid"] for k in keys}) == len(keys), "Shared process")
            for key in keys:
                item = group[key]
                need(
                    item["device"] == expected[key]
                    and isinstance(item["pid"], int)
                    and item["pid"] > 1,
                    "Changed GPU placement",
                )


def batch(launcher, base, keys, timed, selected, refs, controls, pub, guard, note, assigned):
    """Read back and cross-check a whole batch before acknowledging any of its starts."""
    initial = {}
    observed = {}
    tag = "origin" if timed else "check"
    failed = threading.Event()

    def safe():
        guard()
        need(not failed.is_set(), "Another branch failed")

    def confirm():
        safe()
        observed.update(resident(base, keys, timed, assigned))
        for key in keys:
            side = key[:2]
            initial[key] = audit.observation(base, key, tag, refs[side], controls[side])
        safe()

    barrier = threading.Barrier(len(keys), action=confirm, timeout=450)

    def submit(key):
        def publish(path):
            pub.send(path)
            if path.name == tag + ".npz":
                barrier.wait()

        try:
            rows = run.branch(
                launcher,
                base / key,
                key,
                timed,
                selected[key],
                refs[key[:2]],
                [],
                publish,
                safe,
                note,
            )
            # The batch check includes every prior native restart source for this
            # shape. The individual process also checks each observation locally.
            audit.compare(
                {k: v for k, v in rows[0].items() if k != "metrics"},
                {k: v for k, v in initial[key].items() if k != "metrics"},
            )
            return [initial[key], *rows[1:]]
        except BaseException:
            failed.set()
            barrier.abort()
            raise

    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        futures = [pool.submit(submit, k) for k in keys]
        rows = [f.result() for f in futures]
    need(set(initial) == set(keys) == set(observed), "Incomplete gate")
    return dict(zip(keys, rows, strict=True)), observed


def panel(launcher, base, plan, refs, devices, pub, guard, note):
    need(tuple(plan["arms"]) == x.KEYS and plan["solver"] == twins.REVISION, "X1 experiment")
    assigned = placement(devices)
    controls = {side: [] for side in x.SID}
    selected = {}
    for key in x.KEYS:
        guard()
        selected[key] = run.selection(base, key, plan["data"][key[:2]])
        (base / key).mkdir(exist_ok=False)
    proof = {}
    for timed, tag in [(False, "check"), (True, "origin")]:
        proof[tag] = {}
        records = {}
        for keys in batches(devices):
            guard()
            rows, seen = batch(
                launcher, base, keys, timed, selected, refs, controls, pub, guard, note, assigned
            )
            records.update(rows)
            proof[tag].update(seen)
        need(
            tuple(records) == x.KEYS
            and all(len(r) == 1 + int(timed) and r[0]["steps"] == 0 for r in records.values()),
            "Missing starts",
        )
        if not timed:
            pub.save("gate.json", {k: r[0] for k, r in records.items()})
            guard()
            note("all 8 initializations verified before first solver step")
    verify_placement(devices, proof)
    return records, proof
