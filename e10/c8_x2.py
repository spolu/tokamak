"""E10-C8-X2. Original stock solver, 12 continuous trajectories, no inter-frame reset."""

import subprocess

import numpy as np
from forecast.exports import digest
from freerun import continuation, twins

from . import c8_x1 as x
from . import c8_x1_run as prior
from .c8_x1 import need

FIRST = ("nt-em", "nt-ep", "nt-a0", "nt-a1", "pt-ep", "pt-em", "pt-a0", "pt-a1")
SECOND = ("nt-ip", "nt-im", "pt-im", "pt-ip")
KEYS = FIRST + SECOND
TAGS = tuple(f"{i:02}" for i in range(17))
STEPS = 80000


def outputs():
    return {"runtime.json", "gate.json", "report.json"} | {
        f"{key}/{tag}.{ext}" for key in KEYS for tag in ("check", *TAGS) for ext in ("npz", "log")
    }


def driver(source):
    text = x.driver(source)
    for old, new in (
        ("double times[2];", "double times[17];"),
        ("i<=1;", "i<=16;"),
        ("lead<=1;", "lead<=16;"),
        ("++n > 4000", "++n > 80000"),
    ):
        need(text.count(old) == 1, "Changed X1 loop")
        text = text.replace(old, new)
    return text


def placement(devices):
    need(len(devices) == len(set(devices)) == 8, "Expected eight distinct devices")
    return {key: devices[i % 8] for i, key in enumerate(KEYS)}


def verify_placement(devices, proof):
    assigned = placement(devices)
    need(set(proof) == {"check", "live"}, "Missing placement pass")
    for group in proof.values():
        need(set(group) == set(KEYS), "Incomplete placement")
        for wave in (FIRST, SECOND):
            need(len({group[k]["pid"] for k in wave}) == len(wave), "Shared process")
            for key in wave:
                pid = group[key]["pid"]
                need(
                    isinstance(pid, int) and pid > 1 and group[key]["device"] == assigned[key],
                    "Wrong GPU placement",
                )


def resident(wave, pids, assigned, peers):
    need(set(wave) == set(pids) and len(set(pids.values())) == len(wave), "Invalid PID set")
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).splitlines()
    actual = [tuple(s.strip() for s in line.split(",")) for line in lines]
    expected = {(str(pids[k]), assigned[k]) for k in wave}
    # A slow PT lane can still be active when the four NT devices start wave 2.
    allowed = {(str(info["pid"]), assigned[k]) for k, info in peers.items() if k in FIRST[4:]}
    need(
        len(actual) == len(set(actual)) and expected <= set(actual) <= expected | allowed,
        "Unverified CUDA processes",
    )
    return {k: {"pid": pids[k], "device": assigned[k]} for k in wave}


def selection(base, key, spec):
    need(key in KEYS, "Unknown arm")
    if key in x.KEYS:
        return prior.selection(base, key, spec)
    side = key[:2]
    need(spec["sid"] == x.SID[side] and key[3:] in ("a0", "a1"), "Wrong unchanged control")
    result = {}
    for sp in ("elc", "ion"):
        src = base / "bases" / f"{side}-{sp}.bin"
        entry = spec["bases"][sp]
        leaf = f"gkeyll_tcv_miller_scan_{spec['sid']}-{sp}_505.gkyl"
        need(
            entry["key"] == leaf and not src.is_symlink() and digest(src) == entry["sha256"],
            "Control identity",
        )
        result[leaf] = (src, entry["sha256"])
    return result


def initialize(key, dg, source, ref, controls):
    need(key in KEYS and key[:2] == str(ref["side"]), "Changed arm")
    if key in x.KEYS:
        return prior.initialize(key, dg, source, ref, controls)
    metrics = x.inspect(dg, source, ref)
    metrics["source_difference"] = max(x.source_gate(source, prev) for prev in controls or [source])
    state = dg[..., 0] / np.sqrt(8)
    velocity = x.drift(state[8], ref)
    for label in ("d0", "d1"):
        base = ref[label]
        moment = max(x.relative(state[j], base[j]) for j in range(8))
        phi = x.relative(state[8], base[8])
        v = x.drift(base[8], ref)
        vx, vy = (x.relative(a, b) for a, b in zip(velocity, v, strict=True))
        rms = float(np.sqrt(np.mean((velocity[1] - v[1]).mean(1) ** 2)))
        need(
            moment <= 1e-6 and max(phi, vx, vy) <= 1e-7 and rms < 0.01,
            "Unchanged start outside tolerance",
        )
        metrics[label] = {"other": moment, "phi": phi, "vx": vx, "vy": vy, "mean_y_rms": rms}
    controls.append(source.copy())
    return metrics


def events(lines, times, nframes):
    """Replay the accepted clocks; never count a new step beyond the last target."""
    need(len(times) == 17 and nframes in (1, 17), "Clock roster")
    now = times[0]
    lead = n = caps = 0
    records = []
    for line in lines:
        if line.startswith("TWIN step "):
            need(0 < lead < nframes and n < STEPS, "Step outside clock")
            n += 1
            now, cap = continuation.verify_step(line, n, now, times[lead])
            caps += int(cap)
        elif line.startswith("TWIN frame "):
            need(lead < nframes and now == times[lead], "Changed endpoint")
            record = continuation.verify_frame(line, 505 + lead, now, n)
            records.append({**record, "caps": caps, "time_s": float(now)})
            lead += 1
    need(lead == nframes and (n > 0) == (lead > 1), "Missing endpoint")
    return records


def verify_refs(plan, refs):
    need(tuple(plan["arms"]) == KEYS and plan["solver"] == twins.REVISION, "Panel")
    for side, sid in x.SID.items():
        spec = plan["data"][side]
        times = refs[side]["times"]
        need(
            str(refs[side]["side"]) == side
            and spec["sid"] == sid
            and times.shape == (17,)
            and np.array_equal(times, spec["times"])
            and (np.abs(np.diff(times) - 2e-6) < 2e-7).all(),
            "Wrong reference",
        )
