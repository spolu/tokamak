"""Verify deployment, packet identities, loss ledger, exposure and matched 2 µs outcomes."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from gyrofluid import inputs, response
from gyrofluid.ladder import parallel
from gyrofluid.limiter import panel, run
from gyrofluid.spatial import cases
from gyrofluid.spatial import score as base

REV = "12f08f8a53f5cb8d85ce6fa261628d5ccf5212c7"
PIN = "e243ea427c54d0d08e26e83f160cd2baec82d75010a5967b17f300a9dc474aa6"


def archive(job):
    plan, proof, folder = response.checked(job, {REV})
    files = plan["files"]
    code = "".join(files[k] for k in sorted(files) if not k.startswith("input/"))
    base.require(hashlib.sha256(code.encode()).hexdigest() == PIN, "deployment digest")
    jobs = run.roster(json.loads(base.jobs_bytes(job)))
    base.require(
        {k for k in files if k.startswith("input/")}
        == {"input/jobs.json", *("input/" + run.stem(j) + ".bin" for j in jobs)},
        "packet set",
    )
    base.require(
        {p.name for p in folder.iterdir()} == {run.name(j) for j in jobs}, "incomplete receipts"
    )
    base.require(
        proof["exit"] in (0, 1) and int((folder.parent / "status").read_text()) == proof["exit"],
        "wrong terminal status",
    )
    return files, proof["exit"], folder, jobs


def active(f):
    core = f[:8, :11]
    face = sum(int(cases._bad(core @ cases._basis(k)).sum()) for k in (1, 2, 4))
    corner = int(cases._bad(core @ cases._basis(7)).sum())
    y = int(cases._bad(f[:8, 11:] @ cases._basis(2)).sum())
    return face + y, corner + y


def compare_active(f, row):
    face, corner = active(f)
    base.require((row["actual_face"], row["actual_corner"]) == (face, corner), "hybrid trace count")


def extend(job, folder, initial, out, first):
    _sid, ny, _tag, arm, width, steps, dt = job
    r = out["runs"][-1]
    extra = dict.fromkeys(
        (
            "accepted_us",
            "first_active",
            "active_pass",
            "max_active_face",
            "max_active_corner",
            "abs_dual",
            "abs_redistribution",
            "gram_us",
        )
    )
    r.update(extra)
    if r["status"] == "rejected":
        return
    tr = out["trace"][first:]
    base.require(tr and len(tr) == len({t["step"] for t in tr}), "clock")
    compare_active(initial, tr[0])
    done = r["status"] == "complete"
    if done:
        field = base.phi(folder / "potential.f64", ny)
        final = base.fields(folder / "final.f64", ny, width, field)
        compare_active(final, tr[-1])
    weighted = arm in run.WEIGHTED
    for t in tr:
        base.require(
            t["pressure_split"] == int(weighted) and 0 <= t["actual_face"] <= t["bad_face"],
            "arm or active trace",
        )
        base.require(
            t["abs_dual"] + 1e-12 >= abs(t["dual_work"]) and t["abs_dual"] <= t["abs_face"] + 1e-12,
            "dual ledger",
        )
        base.require(
            t["redistributed"] >= 0 and (weighted or t["redistributed"] == 0), "electric work"
        )
    base.require(
        all(a["redistributed"] <= b["redistributed"] for a, b in itertools.pairwise(tr)),
        "cumulative work",
    )
    first_bad = next((int(t["step"]) for t in tr if t["actual_face"] or t["actual_corner"]), None)
    r.update(
        accepted_us=dt * 1.0e6 * (1 if done else r["stop_step"] / steps),
        first_active=first_bad,
        active_pass=int(
            done and first_bad is None and not r["gram_hits"] and not any(t["bad_gram"] for t in tr)
        ),
        max_active_face=int(max(t["actual_face"] for t in tr)),
        max_active_corner=int(max(t["actual_corner"] for t in tr)),
        abs_dual=tr[-1]["abs_dual"],
        abs_redistribution=tr[-1]["redistributed"],
        gram_us=(r["gram_step"] * dt * 1.0e6 / steps if r["gram_step"] is not None else None),
    )
    base.require(not r["screen_pass"] or r["active_pass"], "screen ordering")


def reduce(root, job, dest):
    inputs.guard(root, job, dest, Path(__file__).parent)
    files, status, folder, jobs = archive(job)
    out = {
        k: [] for k in ("admission", "runs", "trace", "modes", "stops", "gains", "phase", "fields")
    }
    binaries = {24: set(), 48: set()}
    failed = False
    todo = {run.name(j): j for j in jobs}
    for key, (g, a, b, x, y, bad) in panel.origins(root):
        inputs.guard(job, root, dest)
        sid, ny, tag, arm = key
        entered = not run.reject(sid, arm)
        face, corner = active(x)
        out["admission"].append(
            {
                "run": sid,
                "ny": ny,
                "frame": tag,
                "arm": arm,
                "us": a * 1.0e6,
                "end_us": b * 1.0e6,
                "admit": int(entered),
                "active_face": face if entered else None,
                "active_corner": corner if entered else None,
                **bad,
                **{"target_" + k: v for k, v in cases.check(y).items()},
            }
        )
        source = independent = None
        if entered:
            source = hashlib.sha256(cases.packet(g, x)).hexdigest()
            base.require(files["input/" + run.stem(key) + ".bin"] == source, "origin mismatch")
            independent = parallel.projected(g, x[1] - x[0], "all8")
        for variant in run.schemes(sid, arm):
            for width in run.orders(variant):
                for steps in run.steps(tag):
                    req = [sid, ny, tag, variant, width, steps, b - a]
                    if entered:
                        base.require(todo.pop(run.name(req)) == req, "request drift")
                    case = folder / run.name(req)
                    first = len(out["trace"])
                    exe, stopped = base.one(case, req, source, g, x, y, bad, independent, out)
                    extend(req, case, x, out, first)
                    if exe:
                        binaries[ny].add(exe)
                    failed |= stopped
    base.require(
        not todo
        and all(len(b) == 1 for b in binaries.values())
        and len(out["runs"]) == 120
        and int(failed) == status,
        "terminal status",
    )
    response.output(dest, {k: v for k, v in out.items() if v})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "job", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    reduce(args.root, args.job, args.out)
