"""E3-2b preflight: find exact shared origins in already verified E0 metadata. No solver."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from forecast import data
from forecast.exports import MARKER, cohort, digest, manifest, verify_file

from . import setup
from .inputs import HISTORY, STEPS, origin

# 00193 late start, same solver revision and perturbation as proposed here. Includes setup.
PILOT_SECONDS = (2910.68907243, 2980.811118387)
PILOT_STEPS = (710, 712)
RTX_HOURLY = 1.41  # Paris RTX4500B-1-32G, 20 December 2026, excluding IP, disk and tax.
BUDGET = 1000
PRIOR = 368.63  # Rounded campaign lease estimate, not the available balance.


def align(frame, time_s, revision, kinetic, catalog):
    """Last common checkpoint at or before the original origin. No interpolation or wrap."""
    old = origin(frame, time_s, revision)
    if kinetic["species"] != ["elc", "ion"]:
        raise ValueError("Need both distributions")
    frames = np.asarray(kinetic["frame"])
    if frames.dtype.kind not in "iu" or frames.ndim != 1 or np.any(frames[1:] <= frames[:-1]):
        raise ValueError("Bad kinetic frame order")
    if not len(frames) == len(kinetic["time_s"]) == len(kinetic["revision"]):
        raise ValueError("Unmatched kinetic clocks")
    eligible = np.flatnonzero(frames <= frame[old])
    if not len(eligible):
        raise ValueError("No earlier checkpoint")
    k = int(eligible[-1])
    fid = int(frames[k])
    pos = int(np.searchsorted(frame, fid))
    if pos < STEPS - 1 or frame[pos] != fid or old - pos not in range(5):
        raise ValueError("No supported alignment within one kinetic cadence")
    end = pos + STEPS + 1
    if origin(frame[:end], time_s[:end], revision[:end]) != pos:
        raise ValueError("Incomplete shifted A/B pair")
    if (
        kinetic["time_s"][k] != time_s[pos]
        or kinetic["revision"][k] != revision[pos]
        or catalog["frame_revision"][str(fid)] != revision[pos]
    ):
        raise ValueError("Changed native timestamp or revision")
    for species in kinetic["species"]:
        layout = catalog["layouts"][species]
        if (
            catalog["time_s"][species][str(fid)] != time_s[pos]
            or layout["cells"] != [*data.GRID, 12, 8]
            or layout["basis"] != "gkhybrid"
            or layout["components"] != 48
            or layout["dtype"] != "<f8"
            or layout["order"] != 1
        ):
            raise ValueError("Unmatched native species state")
    return {
        "origin": fid,
        "origin_s": float(time_s[pos]),
        "revision": str(revision[pos]),
        "old_origin": int(frame[old]),
        "shift_us": float((time_s[old] - time_s[pos]) * 1e6),
        "observations": frame[pos + 1 - HISTORY : pos + 1].tolist(),
        "targets": frame[pos + 1 : end].tolist(),
        "targets_s": time_s[pos + 1 : end].tolist(),
    }


def read_checked(folder, name, objects):
    path = folder / name.replace("/", "-")
    verify_file(path, objects[name])
    return json.loads(path.read_bytes())


def preflight(receipts, summaries, replay):
    setup.frozen()
    marker = json.loads((replay / "complete.json").read_bytes())
    if (
        marker["status"] != "complete"
        or marker["trajectories"] != 224
        or marker["revision"] != "65c7753a061ac1543673de29608bbd2f40f4dc58"
    ):
        raise ValueError("Expected the verified E3-2 panel")
    for name in ("baseline.json", "index.json"):
        if digest(replay / name) != marker["files"][name]["sha256"]:
            raise ValueError("Changed replay metadata")
    baseline = json.loads((replay / "baseline.json").read_bytes())
    index = json.loads((replay / "index.json").read_bytes())
    if index["setup"] != digest(setup.FREEZE) or set(baseline) != {
        c.sid for c in cohort("validation")
    }:
        raise ValueError("Wrong cohort or setup")
    rows = {}
    for case in cohort("validation"):
        path = receipts / case.prefix / MARKER
        ref = baseline[case.sid]
        if digest(path) != ref["marker"]:
            raise ValueError("Changed export")
        raw = path.read_bytes()
        manifest(raw, case)
        content = json.loads(raw)
        summary = summaries / case.sid / "summary"
        core, extra, kinetic, catalog = (
            read_checked(summary, name, content["objects"])
            for name in (
                "core/index.json",
                "extended/index.json",
                "kinetic/index.json",
                "catalog.json",
            )
        )
        data.columns(core, extra)
        if (
            core["controls"]
            != dict(zip(data.CONTROLS, (case.kappa, case.delta, case.power), strict=True))
            or catalog["source"]["id"] != case.sid
            or catalog["capture"]["sha256"] != content["source_sha256"]
            or catalog["capture"]["bytes"] != catalog["source"]["listed_bytes"]
        ):
            raise ValueError("Raw source mismatch")
        row = align(*data.clock(core, extra), kinetic, catalog)
        if row["old_origin"] != ref["origin"] or core["time_s"][-STEPS - 1] != ref["origin_s"]:
            raise ValueError("Changed E3-2 origin")
        rows[case.sid] = {
            **row,
            "marker": ref["marker"],
            "raw_sha256": content["source_sha256"],
            "archive_bytes": catalog["capture"]["bytes"],
        }
    return rows


def estimate(pairs, leads):
    if not 1 <= pairs <= 16 or not 1 <= leads <= STEPS:
        raise ValueError("Unsupported restart panel")
    hours = pairs * leads * sum(PILOT_SECONDS) / 3600
    return {
        "origins": pairs,
        "branches": pairs * 2,
        "horizon_us": leads * 2,
        "gpu_hours": round(hours, 3),
        "compute_eur": round(RTX_HOURLY * hours, 2),
    }


def report(rows):
    if set(rows) != {c.sid for c in cohort("validation")}:
        raise ValueError("Incomplete panel")
    shifts = Counter(r["old_origin"] - r["origin"] for r in rows.values())
    full = estimate(len(rows), STEPS)
    return {
        "task": "E3-2b-paired-restarts",
        "stage": "metadata and cost only",
        "validation_origins": len(rows),
        "shift_frames": dict(sorted(shifts.items())),
        "max_shift_us": max(r["shift_us"] for r in rows.values()),
        "revisions": dict(Counter(r["revision"] for r in rows.values())),
        "archive_bytes": sum(r["archive_bytes"] for r in rows.values()),
        "native_coefficients_bytes": int(2 * len(rows) * np.prod(data.GRID) * 12 * 8 * 48 * 8),
        "new_model_trajectories": (len(rows) - shifts[0]) * 14,
        "pilot_seconds": PILOT_SECONDS,
        "pilot_accepted_steps": PILOT_STEPS,
        "rtx_eur_per_gpu_hour": RTX_HOURLY,
        "campaign_ceiling_eur": BUDGET,
        "previous_estimated_leases_eur": PRIOR,
        "full": full,
        "alternatives": [
            estimate(1, 1),
            estimate(1, 4),
            estimate(16, 1),
            estimate(16, 4),
            estimate(4, 16),
            estimate(1, 100),
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipts", "summaries", "replay"):
        parser.add_argument(name, type=Path)
    print(json.dumps(report(preflight(**vars(parser.parse_args()))), indent=2, allow_nan=False))
