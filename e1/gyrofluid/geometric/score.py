"""Verify matched packets and field, conservation, numerical and physical outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response, start
from gyrofluid.geometric import chart, reference
from gyrofluid.limiter import panel, run
from gyrofluid.limiter import score as prior
from gyrofluid.spatial import cases
from gyrofluid.spatial import score as base

REV = "c96029bc88cd8442b992bd31fb7c6f11993cb89d"
PIN = "578d1cbc1fd11393ca4fdd88b5209b6c951246544d9e9fff5c0f466816ea5200"


def _archive(job, revision, pin):
    plan, proof, folder = response.checked(job, {revision})
    files = plan["files"]
    code = "".join(files[k] for k in sorted(files) if not k.startswith(("input/", "geometry/")))
    base.require(hashlib.sha256(code.encode()).hexdigest() == pin, "deployment digest")
    jobs = run.roster(json.loads(base.jobs_bytes(job)))
    base.require(
        {k for k in files if k.startswith(("input/", "geometry/"))}
        == {
            "input/jobs.json",
            *("input/" + run.stem(j) + ".bin" for j in jobs),
            *("geometry/" + j[0] + ".bin" for j in jobs),
        },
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


def archive(job):
    return _archive(job, REV, PIN)


def inventory(g, initial, potential):
    """Same Gauss values; an inventory weighted with either of two Jacobians."""
    n, _, r, h = np.split(initial[:8] @ cases._basis(), 4)
    phi = potential @ cases._basis()
    j = chart.nodal(g)[..., 0][:, None, :, :]
    fields = {
        "ne": n[0],
        "ni": n[1],
        "kinetic": 0.5 * (r + h).sum(0),
        "field": 0.5 * (n[1] - n[0]) * phi,
    }
    dV = np.prod(start.STEP) * 24 / n.shape[2] / 8
    legacy = g[0, :, None, :, None]
    return {k: float(np.sum(a * j) * dV) for k, a in fields.items()} | {
        "old_weight_" + k: float(np.sum(a * legacy) * dV) for k, a in fields.items()
    }


def totals(state, row):
    for col, name in [
        ("number_e", "ne"),
        ("number_i", "ni"),
        ("kinetic", "kinetic"),
        ("field", "field"),
    ]:
        np.testing.assert_allclose(state[name], row[col], rtol=4e-11, atol=2e-14)


def collect(root, job, dest, verified):
    inputs.guard(root, job, dest, Path(__file__).parent)
    files, status, folder, jobs = verified
    out = {
        k: []
        for k in (
            "admission",
            "runs",
            "trace",
            "modes",
            "stops",
            "gains",
            "phase",
            "fields",
            "inventory",
        )
    }
    binaries = {24: set(), 48: set()}
    failed = False
    todo = {run.name(j): j for j in jobs}
    for key, (g, a, b, x, y, bad) in panel.origins(root):
        inputs.guard(job, root, dest)
        sid, ny, tag, arm = key
        entered = not run.reject(sid, arm)
        face, corner = prior.active(x)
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
            geometry = hashlib.sha256(chart.packet(g)).hexdigest()
            base.require(files["input/" + run.stem(key) + ".bin"] == source, "origin mismatch")
            base.require(files["geometry/" + sid + ".bin"] == geometry, "chart identity")
            independent = reference.projected(g, x[1] - x[0])
            balance = inventory(g, x, independent)
            out["inventory"].append({"run": sid, "ny": ny, "frame": tag, "arm": arm, **balance})
        for variant in run.schemes(sid, arm):
            for width in run.orders(variant):
                for steps in run.steps(tag):
                    req = [sid, ny, tag, variant, width, steps, b - a]
                    case = folder / run.name(req)
                    if entered:
                        inputs.guard(case)
                        base.require(todo.pop(run.name(req)) == req, "request drift")
                        base.require(
                            json.loads((case / "receipt.json").read_bytes())["geometry"]
                            == geometry,
                            "wrong geometry",
                        )
                    first = len(out["trace"])
                    exe, stopped = base.one(
                        case,
                        req,
                        source,
                        g,
                        x,
                        y,
                        bad,
                        independent[..., 0] if entered else None,
                        out,
                    )
                    prior.extend(req, case, x, out, first)
                    if exe:
                        binaries[ny].add(exe)
                        np.testing.assert_allclose(
                            base.phi(case / "origin.f64", ny),
                            independent,
                            rtol=2.0e-9,
                            atol=1.0e-10,
                        )
                        totals(balance, out["trace"][first])
                        if not stopped:
                            potential = base.phi(case / "potential.f64", ny)
                            final = base.fields(case / "final.f64", ny, width, potential)
                            totals(inventory(g, final, potential), out["trace"][-1])
                            np.testing.assert_allclose(
                                potential,
                                reference.projected(g, final[1] - final[0]),
                                rtol=2.0e-9,
                                atol=1.0e-10,
                            )
                    failed |= stopped
    base.require(
        not todo
        and all(len(b) == 1 for b in binaries.values())
        and len(out["runs"]) == 120
        and int(failed) == status,
        "terminal status",
    )
    return out


def reduce(root, job, dest):
    inputs.guard(root, job, dest, Path(__file__).parent)
    out = collect(root, job, dest, archive(job))
    response.output(dest, {k: v for k, v in out.items() if v})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "job", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    reduce(args.root, args.job, args.out)
