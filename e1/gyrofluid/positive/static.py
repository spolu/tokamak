"""Independent constraints on failed proposals from the previous unmodified solver."""

import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.geometric import chart
from gyrofluid.geometric import score as previous
from gyrofluid.ladder.cases import verify
from gyrofluid.limiter import run
from gyrofluid.positive import oracle
from gyrofluid.spatial.score import require

DOMAINS = {0: "gauss", 2: "active", 7: "vertices"}
TIERS = ("untouched", "mixed", "energy", "joint", "exchange", "failed")


def probes(exe, cells):
    inputs.guard(exe.parent)
    raw = []
    for u, j in cells:
        if u.shape == (8, 4):
            u = np.pad(u, ((0, 0), (0, 2)))
        require(u.shape == (8, 6) and j.shape == (8,), "input layout")
        raw.append(np.r_[j, u.ravel()])
    data = io.StringIO()
    np.savetxt(data, raw, fmt="%.17g")
    body = subprocess.check_output([exe, "cells"], input=data.getvalue(), text=True)
    table = np.loadtxt(io.StringIO(body), ndmin=2)
    require(table.shape == (len(raw), 51) and np.isfinite(table).all(), "incomplete projection")
    for (u, _), row in zip(cells, table, strict=True):
        yield int(row[0]), int(row[1]), float(row[2]), row[3:].reshape((8, 6))[:, : u.shape[1]]


def check(u, j, domain, tier, v):
    if tier == 5:
        raise ValueError("rejected cell")
    ref = oracle.solve(u, j, active=True)
    require(ref.domain == DOMAINS[domain], "domain mismatch")
    if ref.feasible is not None:
        require(ref.feasible == (tier <= 1), "different mixed feasibility")
    np.testing.assert_array_equal(v[:, 0], u[:, 0])
    diff = j[:, None] * (v[:, :4] - u[:, :4])
    scale = np.sum(j[:, None] * abs(u[:, :4]))
    np.testing.assert_allclose(diff.sum(0)[: (4 if tier < 4 else 3)], 0.0, atol=scale * 1e-12)
    if tier == 0:
        np.testing.assert_array_equal(v[:, :4], u[:, :4])
    if tier <= 2:
        np.testing.assert_array_equal(v[:, [1, 3]], u[:, [1, 3]])
    if tier == 1:
        for axis in (0, 2):
            np.testing.assert_allclose(
                diff[:, 2].reshape(2, 2, 2).sum(axis=axis), 0.0, atol=scale * 1.0e-12
            )
    pts = v
    if domain == 7:
        pts = oracle.vertices(v)
    if domain == 2:
        pts = (v + v[np.arange(8) ^ 2]) * 0.5 + (v - v[np.arange(8) ^ 2]) * (np.sqrt(3) / 2)
    require(oracle.positive(pts).all() and oracle.positive(v).all(), "nonphysical projection")
    if u.shape[-1] == 6:
        require((oracle.ellipse(v) <= 1.0 + 1.0e-11).all(), "Gram projection")
        test = v.copy()
        test[:, 4:] = u[:, 4:]
        keep = oracle.ellipse(test) < 1 - 1.0e-11
        np.testing.assert_array_equal(v[keep, 4:], u[keep, 4:])
    return ref


def measure(root, job, report, binaries, dest):
    inputs.guard(root, job, report, binaries, dest)
    _, _, folder, jobs = previous.archive(job)
    by_name = {run.name(j): j for j in jobs}
    with (report / "stops.csv").open() as f:
        stops = list(csv.DictReader(f))
    require(len(stops) == 104, "previous roster")
    geo = {}
    for sid in ("00194", "00222"):
        g, *_ = verify(root, sid)
        geo[sid] = chart.nodal(g)[..., 0], hashlib.sha256(chart.packet(g)).hexdigest()
    rows = []
    for ny in (24, 48):
        cases = []
        sources = []
        for r in stops:
            if int(r["ny"]) != ny:
                continue
            key = {k: r[k] for k in ("run", "ny", "frame", "arm", "moments", "steps")}
            name = "_".join(key.values())
            case = folder / name
            inputs.guard(case)
            weights, checksum = geo[r["run"]]
            receipt = json.loads((case / "receipt.json").read_bytes())
            file = case / "failure.f64"
            require(
                receipt["geometry"] == checksum
                and receipt["request"] == by_name[name]
                and receipt["exit"] == 3
                and receipt["outputs"][file.name] == run.digest(file),
                "failed proposal identity",
            )
            width = int(r["moments"])
            a = np.fromfile(file, "<f8").reshape((2, 36, 16, ny, 8, width))
            x, y, z = map(int, (r["x"], r["y"], r["z"]))
            j = weights[x, z]
            u = a[int(r["species"] == "ion"), x, z, y].copy()
            require(not oracle.positive(u)[int(r["node"])], "first failed node")
            cases.append((u, j))
            sources.append(key)
        for key, (u, j), (domain, tier, beta, v) in zip(
            sources, cases, probes(binaries / f"check{ny}", cases), strict=True
        ):
            ref = check(u, j, domain, tier, v)
            rows.append(
                key
                | {
                    "domain": ref.domain,
                    "tier": TIERS[tier],
                    "lp_T": ref.margin,
                    "lp_residual": ref.residual,
                    "retained": beta,
                    "change_H": np.sum(j * abs(u[:, 2] - v[:, 2])) / (2 * np.sum(j * u[:, 2])),
                    "change_P": np.sum(j * (v[:, 3] - u[:, 3])),
                    "min_T": oracle.primitive(v)[:, 2:].min(),
                    "adjusted_thirds": int(np.any(u[:, 4:] != v[:, 4:]))
                    if u.shape[1] == 6
                    else None,
                }
            )
    response.output(dest, {"static": rows})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
