"""Verify E0-noise-floor diagnostics and compare each branch to its paired control."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from e0.manifest import PIN, admission
from e0.moment9 import FIELDS
from e0.native import decode
from e0.noise import ORIGINS, RUN, STEM, check_frame

HIGHER = ("elc_M3perp", "ion_M3perp")


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def difference(left, right, step=None, *, storage_unit=1.0):
    """Absolute cell-mean RMS, normalized differences and bit-level checks, without floors."""
    arrays = (left, right) if step is None else (left, right, step)
    if (
        not math.isfinite(storage_unit)
        or storage_unit <= 0
        or left.ndim != 4
        or left.shape[-1] != 8
        or any(
            x.shape != left.shape or x.dtype != np.float64 or not np.isfinite(x).all() for x in arrays
        )
    ):
        raise ValueError("Invalid DG pair")
    with np.errstate(over="raise", invalid="raise"):
        delta = left - right
        means = [x[..., 0] / np.sqrt(8) for x in arrays]
        err = rms(means[0] - means[1])
        ref = rms(means[1])
        dg = rms(delta)
        full = rms(right)
        result = {
            "cell_rms": err,
            "relative_cell_rms": err / ref if ref else None,
            "relative_dg_l2": dg / full if full else None,
            "bitwise_dg": bool(np.array_equal(left.view("u8"), right.view("u8"))),
            # Only the storage diagnostic uses export units. Native M3perp can exceed float32.
            "float32_storage_unit": storage_unit,
            "different_float32_cells": int(
                np.count_nonzero(
                    (means[0] / storage_unit).astype("f4") != (means[1] / storage_unit).astype("f4")
                )
            ),
        }
        if step is not None:
            scale = rms(means[2])
            result.update(step_rms=scale, fraction_of_step=err / scale if scale else None)
        return result


def read_pair(directory, checksums, origin, times, fields):
    """Allow serial vs MPI layout, but require identical physical grid and provenance."""
    pairs = {}
    grid = None
    for name in fields:
        values = []
        for i, t in enumerate(times):
            frame = origin + i
            key = "field" if name == "phi" else name
            path = directory / f"{STEM}-{key}_{frame}.gkyl"
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
                raise ValueError(f"Missing or invalid diagnostic: {path.name}")
            data = path.read_bytes()
            if checksums is not None and hashlib.sha256(data).hexdigest() != checksums.get(path.name):
                raise ValueError(f"Changed diagnostic: {path.name}")
            h, _, array = decode(data)
            check_frame(h, frame, t, ORIGINS[origin], False)
            if grid is None:
                grid = (h.lower, h.upper)
            elif grid != (h.lower, h.upper):
                raise ValueError("Inconsistent diagnostic grid")
            values.append(array)
        pairs[name] = values
    return grid, pairs


def check_receipt(receipt, case):
    if (
        receipt["case"] != case
        or not 1 <= receipt["steps"] <= 5000
        or not math.isfinite(receipt["wall_s"])
        or receipt["wall_s"] <= 0
    ):
        raise ValueError("Invalid continuation receipt")
    for species in ("elc", "ion"):
        key = f"{STEM}-{species}_{case['origin']}.gkyl"
        if receipt["files"].get(key) != case["sources"][species]["sha256"]:
            raise ValueError("Wrong restart digest")


def score(root, origin, branch, *, initial_only=False):
    """A versus archive, B and C versus A. Use the same archived increment as scale."""
    admission(RUN)
    plan = json.loads((root / "inputs/plan.json").read_bytes())
    if (plan["id"], plan["manifest"], plan["controls"]) != (RUN, PIN, [1.7, -0.6, 0.5]):
        raise ValueError("Unexpected pilot plan")
    if branch not in ("A", "B", "C") or origin not in ORIGINS:
        raise ValueError("Unknown branch")
    (a,) = [c for c in plan["cases"] if (c["origin"], c["branch"]) == (origin, "A")]
    times = a["times_s"]
    if len(times) != 2 or not (1.8e-6 < times[1] - times[0] < 2.2e-6):
        raise ValueError("Invalid continuation interval")
    for species in ("elc", "ion"):
        if plan["sha256"][f"{STEM}-{species}_{origin}.gkyl"] != a["sources"][species]["sha256"]:
            raise ValueError("Not an unchanged restart")
    grid, archive = read_pair(root / "native", plan["sha256"], origin, times, FIELDS)
    endpoints = ("start",) if initial_only else ("start", "end")
    fields = FIELDS if branch == "A" else FIELDS + HIGHER
    binary = None
    result = {"origin": origin, "branch": branch, "against": "archive" if branch == "A" else "A"}
    result["initial_only"] = initial_only
    reference = archive
    for label in ["A"] if branch == "A" else ["A", branch]:
        (case,) = [c for c in plan["cases"] if (c["origin"], c["branch"]) == (origin, label)]
        if case["times_s"] != times or case["revision"] != ORIGINS[origin]:
            raise ValueError("Branch revision or time mismatch")
        out = root / "runs" / f"{origin}-{label}"
        checksums = None
        if not initial_only or label != branch:
            receipt = json.loads((out / "reached.json").read_bytes())
            check_receipt(receipt, case)
            if binary is not None and receipt["binary"] != binary:
                raise ValueError("Different executables in paired comparison")
            binary = receipt["binary"]
            checksums = receipt["files"]
            if label == branch:
                result.update(steps=receipt["steps"], wall_s=receipt["wall_s"])
        bounds, values = read_pair(out, checksums, origin, times[: len(endpoints)], fields)
        if bounds != grid:
            raise ValueError("Grid differs from archive")
        if label != branch:
            reference = values
    for i, endpoint in enumerate(endpoints):
        result[endpoint] = {
            k: difference(
                values[k][i],
                reference[k][i],
                archive[k][1] - archive[k][0] if k in archive else None,
                storage_unit=1e30 if k in HIGHER else 1.0,
            )
            for k in fields
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("origin", type=int, choices=ORIGINS)
    parser.add_argument("branch", choices=("A", "B", "C"))
    parser.add_argument("--initial-only", action="store_true", help="Unverified live origin preview")
    args = parser.parse_args()
    report = score(args.root, args.origin, args.branch, initial_only=args.initial_only)
    print(json.dumps(report, indent=2, allow_nan=False))
