"""Verify and score the initial-value fluid perturbations. No trajectory fitting."""

import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from forecast import exports

from . import drive, inputs, start

# Bound to source contents so a subsequent report-only commit cannot change the math.
PROGRAM = ("drive.py", "drive.cpp", "four.cpp", "four.hpp", "check.cpp", "start.py")
REQUEST = {
    "64400ab2f51c6d701a3934a359dbfc953bfe8c35b7e2f1f1cb2a76bc77c10640": "sector",
    "21d554f3aa2943ca96d9449bb3c8c71ba210da1c655c6c8f7ed7c3635cd483c6": "deck",
}
THRESHOLD = 1e-13


def checked(job, revisions=None):
    """Authenticate private output copy against the controller's off-host receipt."""
    inputs.guard(job, job / "fetched/out")
    plan = json.loads((job / "plan.json").read_bytes())
    proof = json.loads((job / "verified.json").read_bytes())
    if (
        (revisions is not None and plan["revision"] not in revisions)
        or plan["name"] != job.name
        or proof["plan"] != exports.digest(job / "plan.json")
        or proof["sha256"] != exports.digest(job / "result.tgz")
        or plan["sha256"] != exports.digest(job / "bundle.tgz")
        or proof["bytes"] != (job / "result.tgz").stat().st_size
    ):
        raise ValueError("unverified lab archive")
    dest = job / "fetched/out"
    found = set()
    with tarfile.open(job / "result.tgz", "r|gz") as ar:
        for member in ar:
            if member.isdir():
                continue
            p = Path(member.name)
            if (
                not member.isfile()
                or not p.is_relative_to("out")
                or ".." in p.parts
                or p in found
                or str(p) != member.name
            ):
                if str(p) in ("worker.log", "status") and member.isfile():
                    continue
                raise ValueError("unexpected archive member")
            found.add(p)
            artifact = job / "fetched" / p
            inputs.guard(artifact)
            if (
                exports.digest(artifact)
                != hashlib.file_digest(ar.extractfile(member), "sha256").hexdigest()
            ):
                raise ValueError("output changed")
    if found != {p.relative_to(dest.parent) for p in dest.rglob("*") if p.is_file()}:
        raise ValueError("extracted file set")
    return plan, proof, dest


def load(path):
    table = np.genfromtxt(io.BytesIO(path.read_bytes()), delimiter=",", names=True, ndmin=1)
    if not len(table) or not np.isfinite(table.view("f8")).all():
        raise ValueError("empty or nonfinite table")
    return table


def score(case, folder, packet, binary, request):
    sid, k, label, ny, sub, _, mode = case
    receipt = json.loads((folder / "receipt.json").read_bytes())
    exit_code = receipt["exit"]
    if (
        receipt["input"] != packet
        or receipt["settings"] != list(case)
        or receipt.get("target", "sector") != request
        or exit_code not in (0, 3)
        or binary.setdefault(ny, receipt["binary"]) != receipt["binary"]
    ):
        raise ValueError("variant receipt")
    files = {"run.log", "modes.csv", "checks.csv"}
    if exit_code:
        files.add("failure.bin")
    if set(receipt["files"]) != files or any(
        exports.digest(folder / p) != receipt["files"][p] for p in files
    ):
        raise ValueError("bad response outputs")
    checks = load(folder / "checks.csv")
    n = len(checks)
    np.testing.assert_array_equal(checks["tick"], np.arange(n))
    np.testing.assert_allclose(checks["time_us"], np.arange(n) * 0.4, atol=1.0e-13, rtol=0.0)
    spec = load(folder / "modes.csv").reshape(n, ny // 2)
    np.testing.assert_array_equal(spec["tick"], np.repeat(np.arange(n)[:, None], ny // 2, axis=1))
    np.testing.assert_array_equal(spec["k"], np.tile(np.arange(1, ny // 2 + 1), (n, 1)))
    data = spec.view("f8").reshape(n, ny // 2, -1)[:, :, 2:]
    log = (folder / "run.log").read_text().strip()
    if (
        np.min(data) < 0
        or min(checks["min_n"].min(), checks["min_T"].min()) <= 0
        or n > 36
        or (exit_code and ("STOP step=" not in log or n == 36))
        or (not exit_code and (n != 36 or log != f"completed {7 * sub} substeps"))
    ):
        raise ValueError("physical stop or accepted-step mismatch")
    # No selected mode or gain for a sentinel; report its full nonzonal RMS.
    tracked = spec[:, (k or 2) - 1]
    ref = "me" if mode == "flow" else "ne"
    initial = tracked[ref][0]
    if k:
        if not initial > THRESHOLD:
            raise ValueError("missing seed")
        np.testing.assert_allclose(tracked["ne"][0], tracked["ni"][0], rtol=0, atol=0)
        if max(np.delete(spec[ref][0], k - 1)) > 1.0e-14:
            raise ValueError("unintended seed mode")
    elif np.any(data[0] != 0):
        raise ValueError("perturbed null control")
    if spec["phi"][0].max() != 0:
        raise ValueError("nonneutral start")
    identifier = {"request": request, "run": sid, "k": k, "test": label}
    row = identifier | {
        "ny": ny,
        "target_W_species": 1.0e6 if request == "deck" else 1.0e6 / 6,
        "elapsed_s": receipt["elapsed"],
        "stop": log if exit_code else "",
        "last_us": checks["time_us"][-1],
        "min_n": checks["min_n"].min(),
        "min_T": checks["min_T"].min(),
        "max_particle_error": max(np.abs(checks[f"number_{s}"]).max() for s in ("e", "i")),
        "max_energy_error": np.abs(checks["energy"]).max(),
        "abs_exchange": checks["exchange_e"][-1] + checks["exchange_i"][-1],
    }
    for s in ("e", "i"):
        # Solver budget powers integrate over tau = c_s t in p0-normalized units.
        row[s + "_heat_MW"] = (
            checks["heat_" + s][-1] * start.N0 * start.EV * start.T0 / checks["time_us"][-1]
            if n > 1
            else None
        )
    size = np.linalg.norm(spec["ne"], axis=1)
    row["max_all_ne"] = size.max()
    row["seed"] = initial if k else None
    row["peak_gain"] = tracked["ne"].max() / initial if k else None
    points = []
    for j in (0, 1, 5, 10, 20, 25, 30, 35):
        if j >= n:
            continue
        a = tracked[j]
        points.append(
            identifier
            | {
                "us": checks["time_us"][j],
                "all_ne": size[j],
                "p0_relative": None if not k else a["ne"] / initial,
                "resolved": None if not k else int(a["ne"] >= THRESHOLD),
                **{name: (a[name] if k else None) for name in spec.dtype.names[2:]},
            }
        )
    ok = k and n == 36
    row["final_ne"] = tracked["ne"][-1] if ok else None
    row["gain"] = row["final_ne"] / initial if ok else None
    row["resolved"] = int(row["final_ne"] >= THRESHOLD) if ok else None
    return row, points


def output(out, tables):
    inputs.guard(out)
    out.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def run(root, job, out):
    inputs.guard(root, out, Path(__file__).parent)
    plan, proof, folder = checked(job)
    body = "".join(plan["files"]["e1/gyrofluid/" + k] for k in PROGRAM)
    pin = hashlib.sha256(body.encode()).hexdigest()
    if pin not in REQUEST:
        raise ValueError("unapproved response implementation")
    request = REQUEST[pin]
    if {p.name for p in folder.iterdir()} != {drive.name(r) for r in drive.roster()}:
        raise ValueError("incomplete response panel")
    runs, points = [], []
    binaries = {}
    for sid in drive.PILOTS:
        packet = hashlib.sha256(start.pack(*start.case_input(root, sid))).hexdigest()
        if plan["files"]["input/" + sid + ".bin"] != packet:
            raise ValueError("wrong frame zero")
        for case in drive.roster():
            if case[0] != sid:
                continue
            rec, rows = score(case, folder / drive.name(case), packet, binaries, request)
            points.extend(rows)
            runs.append(rec)
    if len(set(binaries.values())) != 3 or proof["exit"] != int(any(r["stop"] for r in runs)):
        raise ValueError("wrong panel exit or executable")
    output(out, {"gain": runs, "response": points})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "job", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.root, args.job, args.out)
