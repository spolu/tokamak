"""Post hoc spatial support of pressure loss, without modifying a single state."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.geometric import chart, interval, mixed, thirds
from gyrofluid.geometric.footprint import condition, label
from gyrofluid.ladder.cases import verify
from gyrofluid.limiter import run
from gyrofluid.spatial.score import require


def mean(u, weights):
    n, m, E, P = (u[..., :4] * weights[..., None]).sum(axis=(0, 1)) / weights.sum()
    return (
        100 * (2 * (E - P) / n - (m / n) ** 2)
        if n > 0 and np.isfinite([n, m, E, P]).all()
        else None
    )


def local(u, weights, b):
    # At the first invalid x,z cell in the failed species. Resolve the
    # y ring by radial and parallel Gauss index; combine both y branches.
    require(u.shape[:2] == weights.shape and u.shape[1] == 8 and np.all(weights > 0), "local shape")
    ids = np.arange(8)
    row = {}
    for name, mask in {
        "point": (ids & 5) == (b & 5),
        "other_z": (ids & 5) == ((b ^ 4) & 5),
        "avg_x": (ids & 4) == (b & 4),
        "avg_z": (ids & 1) == (b & 1),
        "cell": ids >= 0,
    }.items():
        row[name + "_eV"] = mean(u[:, mask], weights[:, mask])
    row["n_bad_cells"] = int(condition(u.mean(axis=1)).sum())
    w = (u * weights[..., None]).sum(axis=1) / weights.sum(axis=1, keepdims=True)
    row["n_bad_weighted_cells"] = int(condition(w).sum())
    row["bad_x_pairs"] = int(condition((u[:, ::2] + u[:, 1::2]) / 2).sum())
    row["bad_z_pairs"] = int(condition((u[:, :4] + u[:, 4:]) / 2).sum())
    return row


def measure(root, old_job, new_job, source, dest):
    inputs.guard(root, old_job, new_job, source, dest)
    charts = {}
    chart_hash = {}
    for sid in ("00194", "00222"):
        base, *_ = verify(root, sid)
        charts[sid] = chart.nodal(base)
        chart_hash[sid] = hashlib.sha256(chart.packet(base)).hexdigest()
    records = []
    with (source / "footprint.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["reason"] != "node":
            continue
        ny, width, x, z, b = map(int, (r["ny"], r["moments"], r["x"], r["z"], r["node"]))
        s = int(r["species"] == "ion")
        old = r["operator"] == "previous"
        job = old_job if old else new_job
        path = job / "fetched/out" / "_".join(label(r)) / "failure.f64"
        inputs.guard(path)
        # Input hashes and the exact failed site are checked in footprint.
        receipt = json.loads((path.parent / "receipt.json").read_bytes())
        require(run.digest(path) == receipt["outputs"]["failure.f64"], "changed failed state")
        frame = np.fromfile(path, "<f8").reshape((2, 36, 16, ny, 8, width))
        w = np.ones((ny, 8))
        if not old:
            if r["run"] not in charts:
                raise ValueError("missing chart")
            g = charts[r["run"]]
            require(chart_hash[r["run"]] == receipt["geometry"], "wrong static geometry")
            w = w * g[x, z, :, 0]
        u = frame[s, x, z]
        out = (
            local(u, w, b)
            | mixed.certificate(u, w)
            | thirds.certificate(u, w)
            | interval.refine_undecided(u, w)
        )
        if r["both_Tpar_eV"]:
            np.testing.assert_allclose(
                out["point_eV"], float(r["both_Tpar_eV"]), rtol=1.0e-10, atol=2.0e-11
            )
        else:
            require(out["point_eV"] is None, "inconsistent missing temperature")
        key = {
            k: r[k]
            for k in (
                "operator",
                "run",
                "ny",
                "frame",
                "arm",
                "moments",
                "steps",
                "species",
                "x",
                "z",
                "node",
            )
        }
        records.append(key | out)
    response.output(dest, {"support": records})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
