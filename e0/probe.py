"""Measure transfer-independent postgkyl costs on complete members of a pilot prefix.

This never finalizes an export. The on-disk input can still be growing.
"""

import argparse
import math
import os
import resource
import tarfile
import time
from pathlib import Path

import numpy as np
import postgkyl

from e0.fetch import atomic
from e0.manifest import PIN, admission
from e0.native import decode
from e0.physics import average


def probe(path, temp, samples=8):
    row = admission(path.stem)
    if path.suffix not in (".part", ".tar") or samples < 3:
        raise ValueError("Expected pilot archive and at least three snapshots")
    prefix = "gkeyll_tcv_miller_scan_" + row["id"]
    available = path.stat().st_size
    result = {
        "id": row["id"],
        "manifest_sha256": PIN,
        "postgkyl": postgkyl.__version__,
        "available_bytes": available,
        "partial": True,
        "samples": [],
    }
    revisions = {}
    with tarfile.open(path, "r:") as tar:
        for entry in tar:
            if entry.offset_data + entry.size > available:
                break
            key = entry.name.removeprefix(prefix + "/" + prefix + "-").removesuffix(".gkyl")
            if key not in ("bmag", "b_i") and not (key.startswith("elc_") and key[4:].isdigit()):
                continue
            if not entry.isreg() or not 1 <= entry.size <= 600_000_000:
                raise ValueError("Unexpected member")
            start = time.monotonic()
            h, _, values = decode(tar.extractfile(entry).read(), temp)
            if h.meta["polyOrder"] != 1:
                raise ValueError(h)
            revisions[key.split("_")[0]] = h.meta.get("Git_commit_hash")
            if key in ("b_i", "bmag"):
                if (
                    h.cells not in ((36, 24, 16), (32, 24, 16))
                    or h.meta["basisType"] != "serendipity"
                    or h.components != (8 if key == "bmag" else 24)
                ):
                    raise ValueError(h)
                if key == "bmag" and np.any(average(values) <= 0):
                    raise ValueError("Nonpositive B")
                result["spatial_grid"] = h.cells
                continue
            frame = int(key[4:])
            if (
                h.meta["frame"] != frame
                or h.cells != (*result["spatial_grid"], 12, 8)
                or h.components != 48
                or h.meta["basisType"] != "gkhybrid"
            ):
                raise ValueError(h)
            data = average(values, 5).astype("<f4")
            del values
            elapsed = time.monotonic() - start
            if not np.isfinite(data).all():
                raise ValueError("Invalid kinetic reduction")
            result["kinetic_layout"] = {
                "shape": h.cells,
                "modes": h.components,
                "dtype": h.dtype,
                "bounds": [h.lower, h.upper],
            }
            result["samples"].append(
                {
                    "frame": frame,
                    "seconds": h.meta["time"],
                    "raw_bytes": entry.size,
                    "reduced_bytes": data.nbytes,
                    "read_decode_reduce_s": elapsed,
                }
            )
            if len(result["samples"]) == samples:
                break
    if len(result["samples"]) < samples:
        raise ValueError("Not enough complete kinetic files yet")
    rows = sorted(result["samples"], key=lambda t: t["frame"])
    gaps = np.diff([r["frame"] for r in rows])
    step = math.gcd(*gaps)
    if step <= 0 or np.any(gaps <= 0):
        raise ValueError("Duplicate frames")
    intervals = np.diff([r["seconds"] for r in rows])[gaps == step]
    if not len(intervals) or not np.all(abs(intervals - step * 2e-6) < 0.1e-6):
        raise ValueError("Unresolved snapshot cadence")
    result.update(
        revisions=revisions,
        observed_kinetic_step=step,
        median_interval_us=float(np.median(intervals) * 1e6),
        peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return result


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--temp", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    atomic(args.output, probe(args.path, args.temp))
