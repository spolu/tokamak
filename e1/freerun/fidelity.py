"""E3-3. Audit and score the original 224 trajectories, without inference or selection."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from e0 import reference

from forecast import data
from forecast.exports import REFERENCE, cohort, digest, install, verify_file

from . import free_runs, inputs, score, setup

RECEIPT = "82c8868f59e5e83241e2d639a64e3e399db3952bacfd0a37c858e7986acb70e3"
TAILS = "60d308271d288e312df8831f9210ac5d414a32f700a61f781c21814743dfc8e5"
N = inputs.STEPS


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    buf = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    sha = hashlib.sha256(buf).hexdigest()
    install(path, [buf], {"bytes": len(buf), "sha256": sha})
    return sha


def evidence(root):
    if digest(root / "complete.json") != RECEIPT:
        raise ValueError("Wrong E3-2 completion marker")
    files = read(root / "complete.json")["files"]
    if set(files) != set(free_runs.outputs()):
        raise ValueError("Incomplete trajectory inventory")
    for key in ("index.json", "baseline.json"):
        if digest(root / key) != files[key]["sha256"]:
            raise ValueError("Mismatched panel metadata")
    index = read(root / "index.json")
    if index["setup"] != digest(setup.FREEZE):
        raise ValueError("Replays used different rules")
    return files, index["trajectories"], read(root / "baseline.json")


def tails(root, cases):
    raw = [(root / sid / "proof.json").read_bytes() for sid in sorted(c.sid for c in cases)]
    if hashlib.sha256(b"".join(raw)).hexdigest() != TAILS:
        raise ValueError("Unrecognized Figure 11 window cache")
    return {sid: json.loads(v) for sid, v in zip(sorted(c.sid for c in cases), raw, strict=True)}


def window(receipts, full, case, marker, proof):
    """Use full verified exports, or the previously verified 200-frame Figure 11 tails."""
    if proof is None:
        run = data.load(full, case)
        if run.marker_sha256 != marker:
            raise ValueError("Wrong full export")
        return run
    path = full / case.sid / "truth.npy"
    if proof["marker"] != marker or digest(path) != proof["truth"]:
        raise ValueError("Changed matched truth window")
    folder = receipts / case.prefix
    clock = data.clock(*(read(folder / name / "index.json") for name in ("core", "extended")))
    pos = inputs.origin(*clock)
    frames, times, revisions = (x[-2 * N :] for x in clock)
    if frames[inputs.origin(frames, times, revisions)] != clock[0][pos]:
        raise ValueError("Window changed origin")
    fields = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        fields.shape != (2 * N, 9, *data.GRID)
        or fields.dtype != np.float32
        or not np.isfinite(fields).all()
    ):
        raise ValueError("Invalid native window")
    with np.load(folder / REFERENCE, allow_pickle=False) as ref:
        cut = np.take(fields[..., int(ref["iz"])], ref["ix"], axis=2)
        np.testing.assert_array_equal(cut, ref["moment9"])
    geometry = data.geometry(folder / "core/geometry.npz")
    return data.Run(case, frames, times, revisions, fields, geometry, marker)


def check_baseline(run, folder, geometry, rules, ref):
    pos = inputs.origin(run.frame, run.time_s, run.revision)
    if (run.marker_sha256, run.frame[pos], run.time_s[pos]) != (
        ref["marker"],
        ref["origin"],
        ref["origin_s"],
    ):
        raise ValueError("Unmatched archived origin")
    base = score.baseline(run, geometry, rules)
    # Compare locally reconstructed heat-balance residuals on the same platform. The
    # remote baseline is pinned above; subtracting near-equal floats is platform sensitive.
    free_runs.check_pair(base["pair"], free_runs.reference_pair(folder, run.case, rules))
    for region in (*reference.LOCATIONS, "edge_to_separatrix"):
        for side in ("A", "B", "delta"):
            free_runs.check_pair(base["pair"][region][side], ref["pair"][region][side])
    return base


def measure(path, meta, item, run, geometry, scales, rules, base, ref, name):
    verify_file(path, {"bytes": meta["size"], "sha256": meta["sha256"]})
    with np.load(path, allow_pickle=False) as record:
        for k in ("checkpoint", "sid", "marker", "sha256", "origin", "failure", "failed_lead"):
            if record[k].item() != item[k]:
                raise ValueError("Index and payload differ: " + k)
        out = score.score(record, run, name, geometry, scales, rules, base)
    forecast = out["forecast"]
    n = item["steps"] - int(bool(item["failure"]))
    if (len(forecast["leads"]) if forecast else 0) != n:
        raise ValueError("Unmatched lead support")
    if forecast:
        rho = [r["gkeyll"] for r in forecast["leads"]]
        free_runs.check_pair(rho, ref["decorrelation"]["rho"][:n])
        if n == N and forecast["gkeyll_crossings"] != ref["decorrelation"]["crossings"]:
            raise ValueError("Reference crossing changed")
    out["source"] = meta["sha256"]
    return out


def audit(receipts, full, predictions, evidence_root, dest, *, cached=False, wait=0):
    paths = (receipts, full, predictions, evidence_root, dest, Path.cwd())
    deadline = time.monotonic() + wait

    def guard():
        if any(os.path.lexists(p / "HOLD") for path in paths for p in (path, *path.parents)):
            raise RuntimeError("Scoring held")

    guard()
    rules = setup.frozen()
    files, index, refs = evidence(evidence_root)
    panel = inputs.prepare(receipts)
    cases = cohort("validation")
    proofs = tails(full, cases) if cached else {}
    scores = {}
    for case, marker in zip(cases, panel.validation, strict=True):
        guard()
        sid = case.sid
        folder = receipts / case.prefix
        run = window(receipts, full, case, marker, proofs.get(sid))
        with np.load(folder / "core/geometry.npz", allow_pickle=False) as geo:
            geometry = dict(geo)
        base = check_baseline(run, folder, geometry, rules, refs[sid])
        for name in free_runs.order():
            guard()
            key = f"{name}/{sid}.npz"
            path = predictions / key
            while not path.exists() and time.monotonic() < deadline:
                time.sleep(2)
                guard()
            out = measure(
                path,
                files[key],
                index[key],
                run,
                geometry,
                panel.scales,
                rules,
                base,
                refs[sid],
                name,
            )
            guard()
            scores[key] = save(dest / name / f"{sid}.json", out)
            print(time.strftime("%T"), len(scores), key, out["failures"], flush=True)
    guard()
    if scores.keys() != index.keys():
        raise ValueError("Incomplete outcome panel")
    save(dest / "scores.json", {"receipt": RECEIPT, "setup": digest(setup.FREEZE), "files": scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("receipts", "full", "predictions", "evidence_root", "dest"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--cached", action="store_true", help="Use pinned Figure 11 tails instead of full exports"
    )
    parser.add_argument(
        "--wait", type=int, default=0, help="Total seconds to allow for ongoing staging"
    )
    audit(**vars(parser.parse_args()))
