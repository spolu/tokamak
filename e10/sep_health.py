"""E10-SEP-B/C: publish run-level health and clock summaries, not native frame histories."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast.exports import digest

from e9.score import write

from . import sep_phase as phase
from .sep import guard
from .sep_readout import SCENARIOS


def summarize(arm, directory, pin, times, rows):
    marker = directory / "complete.json"
    if digest(marker) != pin:
        raise ValueError("Changed completion marker")
    obj = json.loads(marker.read_bytes())
    path = directory / "report.json"
    if digest(path) != obj["files"]["report.json"]["sha256"]:
        raise ValueError("Changed clock report")
    report = json.loads(path.read_bytes())
    side, branch = arm.split("-")
    sid = {"nt": phase.NT, "pt": phase.PT}[side]
    job = "high-" + branch if side == "nt" and branch in ("d0", "d1") else arm
    if (
        branch not in (*SCENARIOS, "turn")
        or report["sid"] != sid
        or report["branch"] != branch
        or obj["job"] != job
        or report["job"] != job
        or report["status"] != "complete"
        or obj["status"] != "complete"
        or obj["frames"] != len(times)
        or len(report["records"]) != len(times)
        or [int(r["lead"]) for r in rows] != list(range(17))
    ):
        raise ValueError("Expected complete and ordered observations")

    def field(name):
        values = np.array([float(r[name]) for r in rows])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite diagnostic")
        return values

    records = report["records"]
    np.testing.assert_array_equal(times, report["times_s"])
    np.testing.assert_allclose(field("time_s"), times, rtol=6e-9, atol=0)
    for col, key in (("steps", "steps"), ("caps", "limited"), ("rhs", "rhs")):
        np.testing.assert_array_equal(field(col), [r[key] for r in records])
    origin, end = records[0]["relative_origin_rms"], records[-1]
    if not (
        len(origin) == 9
        and max(origin[:8]) < 1e-5
        and origin[-1] < 0.1
        and np.all(field("face") < 1e-6)
        and np.all(field("opposite_face") > field("face"))
    ):
        raise ValueError("Origin or trace mismatch")
    audit = {
        "arm": arm,
        "outputs": len(rows),
        "duration_us": (times[-1] - times[0]) * 1e6,
        "max_moment_error": max(origin[:-1]),
        "potential_error": origin[-1],
        "trace_max": max(field("face")),
        "opposite_min": min(field("opposite_face")),
        "accepted": end["steps"],
        "caps": end["limited"],
        "rhs": end["rhs"],
        "stage2": end["stage2"],
        "stage3": end["stage3"],
        "wall_to_final_s": end["wall_s"],
    }
    species = []
    for sp, q in (("elc", "e"), ("ion", "i")):
        summary = {"arm": arm, "species": sp}
        for key in ("particles", "kinetic_J"):
            data = field(sp + "_" + key)
            summary[key + "_start"] = data[0]
            summary[key + "_end"] = data[-1]
            summary[key + "_min"] = min(data)
            summary[key + "_max"] = max(data)
            summary[key + "_change_pct"] = 100 * (data[-1] - data[0]) / data[0]
        for end_name in ("lower", "upper"):
            data = field(sp + "_" + end_name + "_parallel")
            summary[end_name + "_outward_per_s"] = data[1:].mean()
        for label, raw in (
            ("n", "bad_n" + q),
            ("Tpar", "bad_T" + q + "_par"),
            ("Tperp", "bad_T" + q + "_perp"),
        ):
            data = field(raw)
            summary[label + "_nonpositive_origin"] = int(data[0])
            summary[label + "_nonpositive_evolved"] = int(data[1:].sum())
            summary[label + "_nonpositive_max"] = int(data.max())
        species.append(summary)
    return audit, species


def main(root, readout, dest):
    guard(root / "verified.json", readout, dest)
    origins = json.loads((root / "origins.json").read_bytes())
    evidence = json.loads((root / "verified.json").read_bytes())
    with (readout / "checks.csv").open() as f:
        rows = list(csv.DictReader(f))
    jobs = {f"{side}-{a}" for side in ("nt", "pt") for a in SCENARIOS}
    if set(evidence) != jobs or len(rows) != 102:
        raise ValueError("Missing or unexpected trajectory")
    audits, balances = [], []
    for arm, ref in evidence.items():
        sid = phase.NT if arm.startswith("nt-") else phase.PT
        clock = phase.clocks(sid, origins[sid])
        group = [r for r in rows if r["arm"] == arm]
        audit, species = summarize(arm, Path(ref["folder"]), ref["pin"], clock, group)
        audits.append(audit)
        balances.extend(species)
    guard(root / "verified.json", readout, dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(dest / "audit.csv", audits)
    write(dest / "inventories.csv", balances)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "readout", "dest"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
