"""Estimate acquisition time and resource cost. No API credentials, downloads or provisioning."""

import argparse
import itertools
import json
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


def transfer(log):
    lines = log.splitlines()
    start = datetime.strptime(lines[0][:24] + " UTC", "%a %b %d %H:%M:%S %Y %Z")
    points = [
        (datetime.fromisoformat(line.split()[0]).replace(tzinfo=None), int(line.split()[1]))
        for line in lines
        if line.endswith("MB/s")
    ]
    if len(points) < 2:
        raise ValueError("Need two or more non-empty transfer updates")
    first, b0 = points[0]
    end, final = points[-1]
    if min((b - a).total_seconds() for (a, _), (b, _) in itertools.pairwise(points)) <= 0 or any(
        y <= x for (_, x), (_, y) in itertools.pairwise(points)
    ):
        raise ValueError("Invalid transfer trace")
    return {
        "first_chunk_s": (first - start).total_seconds(),
        "observed_s": (end - first).total_seconds(),
        "bytes": final,
        "MB_s": (final - b0) / 1e6 / (end - first).total_seconds(),
    }


def projection(sizes, workers, machine, mb_s, wait_s, process_s, extra_h=0.0):
    """Large jobs first, one job per worker. No overlap or test access assumed.

    process_s is non-overlapped seconds per mean-sized file (readback, decoding,
    verification and export), scaled by file size. extra_h is the per-worker
    one-time overhead, e.g. boot and shutdown. Transfer rate is per worker.
    """
    if not (
        1 <= workers <= 8
        and len(sizes) >= workers
        and mb_s > 0
        and min(sizes) > 0
        and min(wait_s, process_s, extra_h) >= 0
    ):
        raise ValueError("Invalid projection parameters")
    hours = [float(extra_h)] * workers
    average = sum(sizes) / len(sizes)
    for size in sorted(sizes, reverse=True):
        idx = hours.index(min(hours))
        hours[idx] += (size / (mb_s * 1e6) + wait_s + process_s * size / average) / 3600
    elapsed = max(hours)
    # Stop and release IP at worker completion. Budget all disks through the last job.
    instances = (CPU[machine] + IP) * sum(hours)
    scratch = workers * LOCAL_GB * SSD * elapsed
    output = OUTPUT_GB * SSD * elapsed
    return {
        "runs": len(sizes),
        "input_TB": sum(sizes) / 1e12,
        "hours": elapsed,
        "worker_hours": sum(hours),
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
    p.add_argument("--machine", choices=CPU, required=True)
    p.add_argument("--remaining", action="store_true")
    args = p.parse_args()
    measurements = [transfer(f.read_text()) for f in args.logs]
    wait = (
        args.wait_min * 60
        if args.wait_min is not None
        else median(r["first_chunk_s"] for r in measurements)
    )
    speed = median(r["MB_s"] for r in measurements)
    print(
        json.dumps(
            {
                "measurements": measurements,
                "workers": args.workers,
                "machine": args.machine,
                "assumed_MB_s_each": speed,
                "wait_s": wait,
                "process_min": args.process_min,
                "remaining": args.remaining,
                "scopes": {
                    n: projection(
                        scope(n, args.remaining),
                        args.workers,
                        args.machine,
                        speed,
                        wait,
                        args.process_min * 60,
                    )
                    for n in (32, 64, 224)
                },
            },
            indent=2,
        )
    )
