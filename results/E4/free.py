"""E4-B endpoint: pair 13-channel feedback with the existing E3 nine-field control."""

import argparse
from pathlib import Path

import numpy as np
from forecast import data, moment13
from forecast.exports import cohort, digest, verify_file
from freerun import diagnostics, fidelity, inputs, runner, setup
from freerun.fidelity import read

from e0 import floor, reference

from ..E3 import fidelity as report
from ..E3.positivity import classify
from . import compare

CONTROL = "faft-zero-xl-400k"
MODEL = moment13.NAME
N = inputs.STEPS


def unpack(rec, run, sha):
    start = inputs.origin(run.frame, run.time_s, run.revision)
    z = rec["standardized"]
    n = len(z)
    sl = slice(start + 1, start + 1 + n)
    if (
        str(rec["checkpoint"]) != MODEL
        or str(rec["sha256"]) != sha
        or str(rec["marker"]) != run.marker_sha256
        or str(rec["sid"]) != run.case.sid
        or rec["origin"] != run.frame[start]
        or rec["origin_s"] != run.time_s[start]
        or not 1 <= n <= N
        or z.shape != (n, 13, *data.GRID)
        or z.dtype != np.float32
        or not np.array_equal(rec["frame"], run.frame[sl])
        or not np.array_equal(rec["time_s"], run.time_s[sl])
    ):
        raise ValueError("Wrong E4-B trajectory, support or clock")
    failure = str(rec["failure"])
    if (
        runner.stop_reason(z[-1]) != failure
        or any(runner.stop_reason(x) for x in z[:-1])
        or rec["failed_lead"] != (n if failure else 0)
        or (not failure and n != N)
    ):
        raise ValueError("Wrong numerical status")
    # Check all thirteen channels for the stop before extracting the shared nine.
    return z[: n - int(bool(failure)), :9], failure


def measure(z, reason, run, geometry, scale, limits, base):
    result = {
        "checkpoint": MODEL,
        "sid": run.case.sid,
        "failures": [],
        "pair": None,
        "validity": None,
        "forecast": None,
    }
    if reason:
        result["failures"].append(reason)
        result["failed_lead"] = len(z) + 1
    if not len(z):
        return result
    fields = z * scale.std[:, None, None, None] + scale.mean[:, None, None, None]
    ix, iz = reference.midplane(geometry["x"], geometry["z"])
    v = diagnostics.validity(fields, ix, iz)
    result["validity"] = v
    result["forecast"] = diagnostics.horizon(
        run.fields[-N - 1], run.fields[-N:][: len(z)], fields, scale.std
    )
    if reason:
        return result
    if np.any(np.array(v["fraction"]) > limits["grid_fraction_limit"]):
        result["failures"].append("grid")
    if np.any(np.array(v["plane_counts"]) > limits["plane_count_limit"]):
        result["failures"].append("midplane")
    if any(v["plane_counts"][:2]):
        result["failures"].append("undefined_density_ratio")
    else:
        try:
            result["pair"] = diagnostics.compare(
                diagnostics.plane(fields, geometry), base["target"], limits["thresholds"]
            )
        except FloatingPointError:
            result["failures"].append("nonfinite_diagnostic")
    report.check_validity(result, limits)
    return result


def collect(receipts, full, e3, scores, control, job, limits, cached):
    files, _, refs = fidelity.evidence(e3)
    index = read(scores / "scores.json")
    if index["receipt"] != fidelity.RECEIPT or index["setup"] != digest(setup.FREEZE):
        raise ValueError("Wrong E3 scores")
    run_info = read(job / "complete.json")
    if (
        run_info["revision"] != compare.REVISION
        or run_info["job"] != "xl"
        or run_info["status"] != "complete"
        or run_info["steps"] != moment13.PLAN.updates
        or run_info["files"].keys() != set(moment13.artifacts())
    ):
        raise ValueError("No complete E4-B endpoint")

    def checked(k):
        meta = run_info["files"][k]
        path = job / "evidence" / k
        verify_file(path, {"bytes": meta["size"], "sha256": meta["sha256"]})
        return path

    compare.match(compare.control_file(control, "identity.json"), read(checked("identity.json")))
    sha = run_info["files"]["recover/100000.pt"]["sha256"]
    if (
        read(job / "audit-100000.json")["digest"] != sha
        or read(checked("scores/100000.json"))["checkpoint_sha256"] != sha
    ):
        raise ValueError("Unverified endpoint")
    panel = inputs.prepare(receipts)
    cases = cohort("validation")
    proofs = fidelity.tails(full, cases) if cached else {}
    result = {CONTROL: {}, MODEL: {}}
    split = np.zeros((2, data.GRID[0]), dtype=int)
    for case, marker in zip(cases, panel.validation, strict=True):
        sid = case.sid
        path = scores / CONTROL / (sid + ".json")
        key = f"{CONTROL}/{sid}.npz"
        if digest(path) != index["files"][key]:
            raise ValueError("Changed E3 control outcome")
        old = read(path)
        if (old["checkpoint"], old["sid"], old["source"]) != (CONTROL, sid, files[key]["sha256"]):
            raise ValueError("Unmatched control")
        report.check_validity(old, limits)
        result[CONTROL][sid] = old
        run = fidelity.window(receipts, full, case, marker, proofs.get(sid))
        with np.load(checked(f"replay/{sid}.npz"), allow_pickle=False) as rec:
            z, reason = unpack(rec, run, sha)
        folder = receipts / case.prefix
        with np.load(folder / "core/geometry.npz", allow_pickle=False) as geo:
            geometry = dict(geo)
        base = fidelity.check_baseline(run, folder, geometry, limits, refs[sid])
        scale = panel.scales.fields
        result[MODEL][sid] = measure(z, reason, run, geometry, scale, limits, base)
        if not reason:
            counts = classify(*(z[:, j] * scale.std[j] + scale.mean[j] for j in (0, 2, 4)))
            grid = np.asarray(result[MODEL][sid]["validity"]["by_lead_and_x"])
            np.testing.assert_array_equal(counts.sum(axis=0), grid[:, 2].sum(axis=0))
            split += counts
    return result, refs, split


def export(receipts, full, e3, scores, control, job, out, *, cached=False):
    limits = setup.frozen()
    result, refs, split = collect(receipts, full, e3, scores, control, job, limits, cached)
    tables = {
        k: []
        for k in (
            "outcomes",
            "validity",
            "invalid_support",
            "crossings",
            "horizon",
            "radial",
            "physics",
            "power",
            "transport",
        )
    }
    for name, panel in result.items():
        for sid, r in panel.items():
            tables["outcomes"].append(
                {
                    "checkpoint": name,
                    "run": sid,
                    "failed_lead": r.get("failed_lead"),
                    "failures": ";".join(r["failures"]),
                    "physical_pair": int(r["pair"] is not None),
                }
            )
        # Never pass off a shortened window or a surviving subset as a full cohort.
        if not any(r.get("failed_lead") for r in panel.values()):
            report.validity(name, panel, tables, limits)
        for group, ids in report.groups():
            key = {"checkpoint": name, "group": group, "runs": len(ids)}
            rows = [panel[s] for s in ids]
            if all(r["forecast"] and r["forecast"]["complete"] for r in rows):
                report.horizon(rows, key, tables)
            ab = floor.aggregate({s: refs[s]["pair"] for s in ids}, ids=ids)
            report.comparisons({s: panel[s]["pair"] for s in ids}, key, ab, limits, tables)
    if not any(r.get("failed_lead") for r in result[MODEL].values()):
        tables["positivity"] = [
            {
                "checkpoint": MODEL,
                "cell": i,
                "nonpositive_M2par": nonpositive,
                "positive_M2par": positive,
            }
            for i, (nonpositive, positive) in enumerate(split.T)
        ]
    out.mkdir(parents=True, exist_ok=True)
    for k, rows in tables.items():
        report.write(out / (k + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipts", "full", "e3", "scores", "control", "job", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--cached", action="store_true")
    export(**vars(parser.parse_args()))
