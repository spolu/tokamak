"""Estimate acquisition time and resource cost. No API credentials, downloads or provisioning."""

import argparse
import itertools
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import median

from e0.manifest import runs

# EUR/hour, Paris 2, checked 14 Dec 2026. Provisioned storage, not utilized bytes.
CPU = {"DEV1-L": 0.04284, "PRO2-S": 0.22338}
IP = 0.005
SSD = 0.000130
LOCAL_GB = 410 + 20
OUTPUT_GB = 1000


def trace(log):
    lines = log.splitlines()
    points = [
        (datetime.fromisoformat(line.split()[0]).replace(tzinfo=None), int(line.split()[1]))
        for line in lines
        if line.endswith("MB/s")
    ]
    if len(points) < 2:
        raise ValueError("Need two or more non-empty transfer updates")
    if min((b - a).total_seconds() for (a, _), (b, _) in itertools.pairwise(points)) <= 0 or any(
        y <= x for (_, x), (_, y) in itertools.pairwise(points)
    ):
        raise ValueError("Invalid transfer trace")
    return points


def concurrent(logs):
    """Interpolate cumulative bytes to identical start/end times on all streams."""
    streams = [trace(log) for log in logs]
    start = max(x[0][0] for x in streams)
    end = min(x[-1][0] for x in streams)
    if start >= end:
        raise ValueError("No concurrent progress interval")

    def count(stream, t):
        for (t1, b1), (t2, b2) in itertools.pairwise(stream):
            if t1 <= t <= t2:
                return b1 + (b2 - b1) * ((t - t1) / (t2 - t1))
        raise ValueError("Out of range")

    dt = (end - start).total_seconds()
    speeds = [(count(x, end) - count(x, start)) / 1e6 / dt for x in streams]
    return {
        "start_utc": start.isoformat(),
        "end_utc": end.isoformat(),
        "observed_s": dt,
        "MB_s_each": speeds,
        "total_MB_s": sum(speeds),
    }


def transfer(log):
    start = datetime.strptime(log[:24] + " UTC", "%a %b %d %H:%M:%S %Y %Z")
    points = trace(log)
    first, b0 = points[0]
    end, final = points[-1]
    return {
        "first_chunk_s": (first - start).total_seconds(),
        "observed_s": (end - first).total_seconds(),
        "bytes": final,
        "MB_s": (final - b0) / 1e6 / (end - first).total_seconds(),
    }


def projection(
    sizes,
    workers,
    machine,
    mb_s,
    wait_s,
    process_s,
    extra_h=0.0,
    *,
    slots=None,
    hypothetical=False,
    milestones=None,
):
    """Largest first within each priority group. One archive per worker.

    milestones maps readiness labels to cumulative job counts in sizes.
    Prioritize dispatch without waiting for all previous jobs to finish.

    A tape slot covers staging, retries and transfer, not local processing.
    Workers can process while other workers hold slots. Include queueing in cost.

    process_s is non-overlapped seconds per mean-sized file (readback, decoding,
    verification and export), scaled by file size. extra_h is the per-worker
    one-time overhead, e.g. boot and shutdown. Transfer rate is per worker.
    Hypothetical mode only changes the planning ceiling; no worker control here.
    """
    slots = workers if slots is None else slots
    if not (
        1 <= slots <= workers <= len(sizes)
        and (hypothetical or workers <= 8)
        and mb_s > 0
        and min(sizes) > 0
        and min(wait_s, process_s, extra_h) >= 0
    ):
        raise ValueError("Invalid projection parameters")
    hours = [float(extra_h)] * workers
    available = [0.0] * slots
    queued = 0.0
    average = sum(sizes) / len(sizes)
    milestones = milestones or {"all": len(sizes)}
    ends = list(milestones.values())
    if ends[-1] != len(sizes) or sorted(set(ends)) != ends or ends[0] < 1:
        raise ValueError("Invalid acquisition milestones")
    first = 0
    ready = {}
    for label, end in milestones.items():
        for size in sorted(sizes[first:end], reverse=True):
            idx = hours.index(min(hours))
            slot = available.index(min(available))
            start = max(available[slot], hours[idx])
            queued += start - hours[idx]
            available[slot] = start + (size / (mb_s * 1e6) + wait_s) / 3600
            hours[idx] = available[slot] + (process_s * size / average) / 3600
        ready[label] = max(hours)
        first = end
    elapsed = max(hours)
    # Stop and release IP at worker completion. Budget all disks through the last job.
    instances = (CPU[machine] + IP) * sum(hours)
    scratch = workers * LOCAL_GB * SSD * elapsed
    output = OUTPUT_GB * SSD * elapsed
    return {
        "runs": len(sizes),
        "input_TB": sum(sizes) / 1e12,
        "workers": workers,
        "block_GB": workers * LOCAL_GB + OUTPUT_GB,
        "minimum_24h_MB_s": sum(sizes) / 86400e6,
        "minimum_24h_slots": math.ceil((sum(sizes) / (mb_s * 1e6) + len(sizes) * wait_s) / 86400),
        "hours": elapsed,
        "ready_hours": ready,
        "slots": slots,
        "worker_hours": sum(hours),
        "queued_worker_hours": queued,
        "compute_ipv4_eur": instances,
        "worker_disks_eur": scratch,
        "output_disk_eur": output,
        "eur": instances + scratch + output,
    }


def scope(n, remaining):
    if n not in (32, 64, 224):
        raise ValueError("Unknown scope")
    return [
        x["listed_bytes"]
        for x in runs()
        if x["geometry_role"] == "select"
        or (
            x["geometry_role"] == "fit"
            and (8 if remaining else 0) < x["geometry_first_train_size"] <= n
        )
    ]


def after_pilot():
    """Only the 72 additional runs in validation → train32 → train64 order."""
    rows = runs()
    sizes = [row["listed_bytes"] for row in rows if row["geometry_role"] == "select"]
    ends = {"validation": len(sizes)}
    for n in (32, 64):
        sizes.extend(
            row["listed_bytes"]
            for row in rows
            if row["geometry_role"] == "fit" and row["geometry_first_train_size"] == n
        )
        ends[f"train{n}+validation"] = len(sizes)
    if list(ends.values()) != [16, 40, 72] or sorted(sizes) != sorted(scope(64, True)):
        raise ValueError("Unexpected post-pilot cohort")
    return sizes, ends


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument(
        "--process-min",
        type=float,
        required=True,
        help="explicit assumption or pilot measurement per mean run",
    )
    p.add_argument("--wait-min", type=float, help="override initial wait (include retries/backoff)")
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--slots", type=int, help="maximum concurrent tape sessions")
    p.add_argument("--mb-s", type=float, help="scenario MB/s per transfer, overrides concurrent median")
    p.add_argument("--machine", choices=CPU, required=True)
    p.add_argument("--remaining", action="store_true")
    p.add_argument(
        "--validation-first",
        action="store_true",
        help="only the post-pilot E1–E3 queue, with milestone times",
    )
    p.add_argument("--hypothetical", action="store_true", help="model a larger fleet on paper only")
    args = p.parse_args()
    if args.validation_first and not args.remaining:
        p.error("--validation-first requires --remaining")
    logs = [f.read_text() for f in args.logs]
    measurements = [transfer(log) for log in logs]
    overlap = concurrent(logs)
    wait = (
        args.wait_min * 60
        if args.wait_min is not None
        else median(r["first_chunk_s"] for r in measurements)
    )
    speed = median(overlap["MB_s_each"]) if args.mb_s is None else args.mb_s
    cohorts = (
        {"E1-E3": after_pilot()}
        if args.validation_first
        else {n: (scope(n, args.remaining), None) for n in (32, 64, 224)}
    )
    print(
        json.dumps(
            {
                "measurements": measurements,
                "overlap": overlap,
                "workers": args.workers,
                "machine": args.machine,
                "assumed_MB_s_each": speed,
                "wait_s": wait,
                "process_min": args.process_min,
                "remaining": args.remaining,
                "scopes": {
                    n: projection(
                        sizes,
                        args.workers,
                        args.machine,
                        speed,
                        wait,
                        args.process_min * 60,
                        slots=args.slots,
                        hypothetical=args.hypothetical,
                        milestones=ends,
                    )
                    for n, (sizes, ends) in cohorts.items()
                },
            },
            indent=2,
        )
    )
