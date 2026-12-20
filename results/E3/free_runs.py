"""E3-2 aggregates. Read the verified private baseline and index, never individual C fields."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from forecast.data import FIELDS
from forecast.exports import cohort, digest
from freerun import setup
from freerun.free_runs import first_crossing, order, outputs
from freerun.inputs import STEPS, endpoints

from e0 import floor

HERE = Path(__file__).parent


def groups():
    panel = cohort("validation")
    yield "all", [c.sid for c in panel]
    for group in sorted({c.group for c in panel}):
        yield group, [c.sid for c in panel if c.group == group]


def summarize(refs):
    if set(refs) != {c.sid for c in cohort("validation")}:
        raise ValueError("Unmatched validation support")
    curves = []
    summary = {}
    for name, ids in groups():
        x = [refs[sid]["decorrelation"] for sid in ids]
        if any(len(r["rho"]) != STEPS or len(r["crossings"]) != len(FIELDS) for r in x):
            raise ValueError("Incomplete Gkeyll reference")
        field_summary = {}
        for channel, field in enumerate(FIELDS):
            rows = [r["crossings"][channel] for r in x]
            for run, row in zip(x, rows, strict=True):
                if first_crossing([z[channel] for z in run["rho"]]) != row:
                    raise ValueError("Changed crossing")
            hits = [r["lead_us"] for r in rows if r["status"] == "crossed"]
            field_summary[field] = {
                "crossed": len(hits),
                "at_first_lead": hits.count(2),
                "range_us": [min(hits), max(hits)] if len(hits) == len(ids) else None,
                "not_reached": sum(r["status"] == "not_reached" for r in rows),
                "undefined": sum(r["status"] == "undefined" for r in rows),
                "median_p90_us": np.quantile(hits, [0.5, 0.9]).tolist()
                if len(hits) == len(ids)
                else None,
            }
            for i in range(STEPS):
                values = [r["rho"][i][channel] for r in x]
                n = len(values) - values.count(None)
                median = float(np.median(values)) if n == len(ids) else None
                curves.append((name, field, 2 * (i + 1), n, median))
        pairs = {sid: refs[sid]["pair"] for sid in ids}
        ab = floor.aggregate(pairs, ids=ids)
        table = "\n".join(floor.physics_table({"summary": ab, "runs": pairs}))
        published = (HERE.parent / "E0/validation.md").read_text().split("## core ·")[0]
        if table not in published:
            raise ValueError(f"Gkeyll A/B table differs from E0: {name}")
        stats = [v for region in ab.values() for v in region.values()]
        summary[name] = {
            "runs": len(ids),
            "crossings": field_summary,
            "ab_entries": len(stats),
            "ab_unresolved": sum(v["median_p90"] is None for v in stats),
            "ab_drift_flagged": sum(bool(v.get("drift_pairs")) for v in stats),
            "ab_sampling_flagged": sum(bool(v.get("inconclusive_pairs")) for v in stats),
        }
    return summary, curves


def outcomes(index, refs):
    rows = index["trajectories"]
    if set(rows) != set(outputs()[1:-1]) or index["setup"] != digest(setup.FREEZE):
        raise ValueError("Unmatched panel or calibration")
    result = {}
    for name in order():
        entries = []
        for case in cohort("validation"):
            record = rows[f"{name}/{case.sid}.npz"]
            reason = record["failure"]
            if (
                record["sid"] != case.sid
                or record["checkpoint"] != name
                or record["origin"] != refs[case.sid]["origin"]
                or record["marker"] != refs[case.sid]["marker"]
                or record["sha256"] != endpoints()[name]["sha256"]
                or not 1 <= record["steps"] <= STEPS
                or reason not in ("", "runaway", "nonfinite")
                or record["failed_lead"] != (record["steps"] if reason else 0)
                or (not reason and record["steps"] != STEPS)
            ):
                raise ValueError("Mislabeled trajectory")
            entries.append(record)
        result[name] = {
            "complete": sum(not r["failure"] for r in entries),
            "nonfinite": sum(r["failure"] == "nonfinite" for r in entries),
            "runaway": sum(r["failure"] == "runaway" for r in entries),
            "saved_frames": sum(r["steps"] for r in entries),
            "replay_seconds": round(sum(r["elapsed_s"] for r in entries), 3),
        }
    return result


def export(private):
    setup.frozen()
    marker = json.loads((private / "complete.json").read_bytes())
    if (
        marker["revision"] != "65c7753a061ac1543673de29608bbd2f40f4dc58"
        or marker["status"] != "complete"
        or marker["trajectories"] != 224
        or set(marker["files"]) != set(outputs())
    ):
        raise ValueError("Not the complete E3-2 run")
    for filename in ("baseline.json", "index.json"):
        if digest(private / filename) != marker["files"][filename]["sha256"]:
            raise ValueError("Changed private input")
    refs = json.loads((private / "baseline.json").read_bytes())
    index = json.loads((private / "index.json").read_bytes())
    summary, curves = summarize(refs)
    models = outcomes(index, refs)
    result = {
        "task": "E3-2-free-runs",
        "setup": index["setup"],
        "revision": marker["revision"],
        "gpu": index["gpu"],
        "torch": index["torch"],
        "cuda": index["cuda"],
        "numpy": index["numpy"],
        "peak_bytes": index["peak_bytes"],
        "models": models,
        "gkeyll": summary,
    }
    with (HERE / "free-runs.json").open("w") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    with (HERE / "correlation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["group", "field", "lead_us", "defined", "median_correlation"])
        writer.writerows(curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    export(parser.parse_args().private)
