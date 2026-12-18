"""Offline pilot review. Match every measurement to its export before advancing to train32."""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from e0 import floor
from e0.catalog import capture_row
from e0.fetch import atomic
from e0.manifest import PILOT, PIN, digest
from e0.physics import CORE, EV, UNITS
from e0.reference import LOCATIONS, WINDOW, forecast_targets

BUNDLES = ("core", "extended", "kinetic")
PAYLOAD = {
    "core": {"fields.npy", "geometry.npz"},
    "extended": {"fields.npy"},
    "kinetic": {"distribution.npy", "velocity.npz"},
}


def read(path):
    return json.loads(path.read_bytes())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def moment_errors(reconstruction, frames):
    """Report worst modal RMS relative to peak signal RMS per component, not a near-zero frame."""
    check(not reconstruction["missing_comparisons"], "Missing DG comparisons")
    rows = reconstruction["frame_error_rms_reference_rms"]
    labels = {
        f"{s}_{k}:{i}"
        for s in ("elc", "ion")
        for k, n in [("M0", 1), ("M1", 1), ("M2par", 1), ("M2perp", 1), ("BiMaxwellianMoments", 4)]
        for i in range(n)
    }
    check(set(rows) == labels, "Incomplete species or moment support")
    out = {}
    for key, values in rows.items():
        a = np.asarray(values, dtype=float)
        check(
            a.shape == (len(frames), 3)
            and np.array_equal(a[:, 0], frames)
            and np.isfinite(a).all()
            and (a[:, 1:] >= 0).all(),
            "Bad DG support: " + key,
        )
        peak = float(a[:, 2].max())
        check(peak > 0, "No DG reference signal: " + key)
        out[key] = float(a[:, 1].max() / peak)
    return out


def audit_export(folder, *, extension=False, validation=False):
    """Companion files in folder: checked.json, summary/{report, catalog, ...}."""
    checkinfo = read(folder / "checked.json")
    src = folder / "summary"
    report = read(src / "report.json")
    sid = report["id"]
    row = capture_row(sid, extension=extension, validation=validation)
    marker = report["capture"]
    check(
        marker["manifest_sha256"] == PIN
        and marker["id"] == sid
        and marker["bytes"] == row["listed_bytes"]
        and re.fullmatch("[a-f0-9]{64}", marker["sha256"]),
        "Bad capture",
    )
    check(
        digest(src / "report.json") == checkinfo["report_sha256"]
        and digest(src / "reference.npz") == checkinfo["reference_sha256"],
        "Summary checksum mismatch",
    )
    for key in ("catalog", "reconstruction"):
        check(digest(src / f"{key}.json") == report[key + "_sha256"], "Unverified " + key)
    catalog = read(src / "catalog.json")
    check(catalog["source"] == row and catalog["capture"] == marker, "Wrong catalog")
    indices = {}
    for key in BUNDLES:
        bundle = report["exports"][key]
        path = src / f"{key}-index.json"
        files = bundle["files"]
        check(
            PAYLOAD[key] <= files.keys()
            and all(
                v["bytes"] > 0 and re.fullmatch("[a-f0-9]{64}", v["sha256"]) for v in files.values()
            ),
            "Missing exported arrays or hashes",
        )
        check(
            0
            < bundle["bytes"]
            == sum(v["bytes"] for v in bundle["files"].values())
            == checkinfo["sizes"][key],
            "Bundle size mismatch",
        )
        check(digest(path) == bundle["files"]["index.json"]["sha256"], "Wrong " + key + " index")
        indices[key] = read(path)
    c, e, k = [indices[name] for name in BUNDLES]
    check(tuple(c["fields"]) == CORE and tuple(c["units"]) == UNITS, "Unexpected core fields")
    series = {f"series/{name}.npz" for name in e["time_series"]}
    check(
        series
        and series
        == {name for name in report["exports"]["extended"]["files"] if name.startswith("series/")},
        "Incomplete series bundle",
    )
    check(all(c[key] == e[key] for key in ("time_s", "frame", "revision")), "Core/extended mismatch")
    clocks = report["clocks"]
    check(
        not clocks["incomplete_core"] and not clocks["noncoincident_kinetic"] and not e["missing"],
        "Incomplete diagnostic support; inspect before proceeding",
    )
    for label, idx in [("core", c), ("kinetic", k)]:
        ck = clocks[label]
        check(
            not ck["missing"]
            and ck["count"] == len(idx["time_s"]) == len(idx["frame"]) == len(idx["revision"])
            and ck["step"] in ((1,) if label == "core" else (5, 10)),
            "Invalid clock: " + label,
        )
        for frame, t, r in zip(idx["frame"], idx["time_s"], idx["revision"], strict=True):
            check(
                catalog["time_s"]["field"][str(frame)] == t
                and catalog["frame_revision"][str(frame)] == r,
                "Timestamp or revision mismatch",
            )
    _, ref = floor.load(src / "reference.npz", extension=extension, validation=validation)
    check(
        str(ref["report_hash"]) == checkinfo["report_sha256"] and str(ref["id"]) == sid,
        "Wrong reference",
    )
    check(
        {str(ref["reference_revision"])} == set(c["revision"][-2 * WINDOW :])
        and np.array_equal(ref["frame"], c["frame"][-2 * WINDOW :])
        and np.array_equal(ref["time_s"], c["time_s"][-2 * WINDOW :]),
        "Wrong final pair",
    )
    check(int(ref["forecast_origins"]) == forecast_targets(c["frame"]).sum(), "Wrong forecast support")
    errors = moment_errors(read(src / "reconstruction.json"), k["frame"])
    identity = ref["moment9_identity"]
    check(identity.shape == (4,) and (identity >= 0).all(), "Missing M0/M2 checks")
    flow = ref["check_rmse_rms_max"]
    check(flow.shape == (6, 3) and (flow[:, 1] > 0).all(), "Missing independent flux checks")
    return sid, {
        "recipe": checkinfo["revision"],
        "report": checkinfo["report_sha256"],
        "sizes": checkinfo["sizes"],
        "cells": catalog["layouts"]["field"]["cells"],
        "clocks": {key: clocks[key] for key in ("core", "kinetic")},
        "solver_switches": clocks["revision_start_frames"],
        "max_dg_rms_over_peak": errors,
        "moment9_relative_rms": dict(zip(("M0e", "M0i", "M2e", "M2i"), identity.tolist(), strict=True)),
        "midplane_relative_rmse": dict(
            zip(ref["check_names"].tolist(), (flow[:, 0] / flow[:, 1]).tolist(), strict=True)
        ),
        "series_with_gaps": [s for s, v in e["time_series"].items() if v["latest_gaps"]],
        "roundtrip": report["roundtrip_relative_p50_p90_max"],
        "elapsed_s": report["elapsed_s"],
    }


def check_transport(ref, result):
    """Separate calculation: integrate each time trace with explicit binormal weights."""
    worst = 0.0
    for i, region in enumerate(LOCATIONS):
        weight = ref["weight"][i]
        check(
            (weight > 0).all() and np.isclose(weight.sum(), 1, rtol=0, atol=1e-12),
            "Bad binormal weights",
        )
        for window, side in enumerate(("A", "B")):
            sl = slice(window * WINDOW, (window + 1) * WINDOW)
            for tag in ("e", "i"):
                temp = (ref["Tpar" + tag][sl, i] + 2 * ref["Tperp" + tag][sl, i]) / 3
                flux = ref["Gamma" + tag][sl, i]
                avg = np.average(flux, axis=1, weights=weight).mean()
                q = 1.5 * EV * np.average(temp * (flux - avg), axis=1, weights=weight).mean()
                row = result[region][side]
                for key, actual, scale in [
                    ("Gamma" + tag, avg, np.max(abs(flux))),
                    ("Q" + tag, q, 1.5 * EV * np.max(abs(temp * flux))),
                ]:
                    err = abs(actual - row[key]) / max(float(scale), 1e-100)
                    check(err < 1e-11, "Independent signed transport check failed: " + key)
                    worst = max(worst, float(err))
    return worst


def review(folders, scorefile, tablefile):
    check(len(folders) == len(PILOT), "Need eight checked pilot exports")
    details = {}
    paths = {}
    for d in folders:
        sid, item = audit_export(d)
        check(sid not in details, "Duplicate pilot")
        details[sid] = item
        paths[sid] = d / "summary/reference.npz"
    check(
        set(details) == set(PILOT) and len({v["recipe"] for v in details.values()}) == 1,
        "Pilot membership or recipe mismatch",
    )
    scores = floor.floor([paths[sid] for sid in PILOT])
    check(
        read(scorefile) == json.loads(json.dumps(scores, allow_nan=False))
        and tablefile.read_text() == floor.table(scores),
        "Pilot table not reproducible",
    )
    projected = scores["moment9"]
    check("runs" in projected, "Nonpositive density in moment9 reference; inspect before proceeding")
    for sid, path in paths.items():
        _, ref = floor.load(path)
        details[sid]["transport_check"] = check_transport(ref, scores["runs"][sid])
        recovered = floor.moment_run(ref)
        details[sid]["moment9_transport_check"] = check_transport(recovered, projected["runs"][sid])
        # Do not assume that dividing cell averages recovers weak DG division.
        details[sid]["moment9_vs_native_rms"] = {
            key: [
                float(np.sqrt(np.mean((recovered[key] - ref[key]) ** 2))),
                float(np.sqrt(np.mean(ref[key] ** 2))),
            ]
            for s in ("e", "i")
            for k in ("n", "u", "Tpar", "Tperp", "T", "Gamma", "thermal")
            for key in [k + s]
        }
        details[sid]["moment9_vs_native_windows"] = {
            region: {
                side: {
                    k: floor.distance(
                        scores["runs"][sid][region][side][k], projected["runs"][sid][region][side][k]
                    )
                    for k in ("E_y", "E_t", "Gammae", "Gammai", "Qe", "Qi")
                }
                for side in ("A", "B")
            }
            for region in LOCATIONS
        }
    return {
        "manifest": PIN,
        "table_sha256": digest(tablefile),
        "scores_sha256": digest(scorefile),
        "pilot": details,
        "total_bytes": {k: sum(v["sizes"][k] for v in details.values()) for k in BUNDLES},
        "status": "Evidence assembled; review reconstruction, timing, support and table before train32.",
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs=8, type=Path)
    p.add_argument("--scores", required=True, type=Path)
    p.add_argument("--table", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = review(args.folders, args.scores, args.table)
    atomic(args.out, result)
    print(result["status"], result["total_bytes"])
