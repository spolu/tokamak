"""Are failed limiter states invalid only at a particular binormal phase?"""

import csv
import json
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.geometric import score
from gyrofluid.limiter import run
from gyrofluid.limiter import score as previous
from gyrofluid.spatial.score import require


def condition(a):
    n, m, E, P = np.moveaxis(a[..., :4], -1, 0)
    return (~np.isfinite(a).all(-1)) | (n <= 0) | (2 * n * (E - P) <= m * m) | (P <= 0)


def summary(ring):
    mean = ring.mean(axis=0)
    n, m, E, P = mean[:4]
    return {
        "points": len(ring),
        "nonphysical": int(condition(ring).sum()),
        "bad_mean": int(condition(mean)),
        "mean_n": float(n) if np.isfinite(n) else None,
        "Tpar_eV": float(100 * (2 * (E - P) / n - (m / n) ** 2))
        if n > 0 and np.isfinite(mean[:4]).all()
        else None,
        "Tperp_eV": float(100 * P / n) if n > 0 and np.isfinite(mean[:4]).all() else None,
    }


def ring_values(failed, x, z, b, s):
    one = failed[s, x, z, :, b]
    other = failed[s, x, z, :, b ^ 2]
    all_nodes = np.stack((one, other), axis=1).reshape(-1, one.shape[-1])
    return summary(one) | {"both_" + k: v for k, v in summary(all_nodes).items()}


def label(r):
    return tuple(r[k] for k in ("run", "ny", "frame", "arm", "moments", "steps"))


def inspect(job, table, archive):
    inputs.guard(job, table, Path(__file__).parent)
    _, _, folder, jobs = archive(job)
    by_name = {run.name(j): j for j in jobs}
    rows = {}
    with (table / "stops.csv").open() as f:
        stops = list(csv.DictReader(f))
    for r in stops:
        key = label(r)
        name = "_".join(key)
        j = by_name[name]
        inputs.guard(folder / name)
        ref = json.loads((folder / name / "receipt.json").read_bytes())
        path = folder / name / "failure.f64"
        require(
            ref["exit"] == 3
            and ref["request"] == j
            and run.digest(path) == ref["outputs"]["failure.f64"],
            "failed output identity",
        )
        require(key not in rows, "duplicate failed output")
        line = {"run": j[0], "ny": j[1], "frame": j[2], "arm": j[3], "moments": j[4], "steps": j[5]}
        location = {
            k: r[k]
            for k in ("species", "x", "z", "y", "node", "step", "stage", "reason", "before_us")
        }
        row = line | location
        if r["reason"] == "node":
            a = np.fromfile(path, "<f8").reshape((2, 36, 16, j[1], 8, j[4]))
            s = {"ion": 1, "elc": 0}[r["species"]]
            x, z, y, b = map(int, (r["x"], r["z"], r["y"], r["node"]))
            require(condition(a[s, x, z, y, b]), "positive failed node")
            row.update(ring_values(a, x, z, b, s))
        rows[key] = row
    with (table / "runs.csv").open() as f:
        roster = list(csv.DictReader(f))
    require({label(r) for r in roster if r["status"] == "stop"} == rows.keys(), "missing failures")
    return rows


def measure(old_job, old_table, new_job, new_table, out):
    inputs.guard(old_job, old_table, new_job, new_table, out)
    a = inspect(old_job, old_table, previous.archive)
    b = inspect(new_job, new_table, score.archive)
    observations = []
    for panel, data in (("previous", a), ("coupled", b)):
        for row in data.values():
            observations.append({"operator": panel, **row})
    keys = dict.fromkeys(k for row in observations for k in row)
    response.output(out, {"footprint": [keys | r for r in observations]})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
