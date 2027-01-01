"""Paired, non-evolving checks on every x0 cell in the four rejected atlas proposals."""

import io
import subprocess
from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.atlas import audit, run
from gyrofluid.geometric import chart, reference
from gyrofluid.inner import oracle
from gyrofluid.ladder.cases import verify
from gyrofluid.positive.oracle import positive
from gyrofluid.spatial.score import require

E = np.linalg.inv(reference.HATS)


def evaluate(exe, raw, j, vertices):
    inputs.guard(exe)
    raw, j = np.asarray(raw), np.asarray(j)
    require(raw.shape == (len(raw), 2, 8, 4) and j.shape == (len(raw), 8), "input layout")
    cases = np.column_stack([np.full(len(raw), int(vertices)), j, raw.reshape(len(raw), 64)])
    buf = io.StringIO()
    np.savetxt(buf, cases, fmt="%.17g")
    result = subprocess.check_output([exe], input=buf.getvalue(), text=True).splitlines()
    require(len(result) == len(raw), "short static check")
    for row in result:
        head, *vals = row.split()
        require(head == "ok", "production rejection: " + row[:90])
        numbers = np.array(vals, float)
        require(numbers.shape == (73,) and np.isfinite(numbers).all(), "static output")
        yield numbers[:9], numbers[9:].reshape(2, 8, 4)


def check(raw, out, j, vertices):
    """Independent root, integral, both species' charge and domain screens."""
    trial = oracle.project(raw, j, vertices=vertices)
    scale = np.max(abs(raw))
    difference = np.max(abs(out - trial)) / scale
    require(difference < 1.0e-10, "different projection")
    w = j @ reference.HATS if vertices else j
    a, b = (E @ q for q in (raw, out)) if vertices else (raw, out)
    require(positive(b).all() and positive(out).all(), "inadmissible projection")
    residual = ((b - a) * w[None, :, None]).reshape(2, 4, 2, 4).sum(axis=2)
    mag = (np.abs(a) * w[None, :, None]).reshape(2, 4, 2, 4).sum(axis=(2, 3))
    err = np.max(abs(residual).sum(axis=2) / mag)
    charge = abs((out[1, :, 0] - out[0, :, 0]) - (raw[1, :, 0] - raw[0, :, 0])).max()
    require(err < 1e-12 and charge < 1e-12, "line or charge drift")
    if positive(a).all():
        np.testing.assert_array_equal(raw, out)
    if not vertices:
        np.testing.assert_array_equal(raw[..., 0], out[..., 0])
    return difference, err, charge


def measure(root, prior, job, exe, dest):
    inputs.guard(root, prior, job, exe, dest, Path(__file__).parent)
    folder, _, receipts = audit.checked(root, prior, job)
    results = []
    for req, r in receipts.items():
        sid, arm = req[:2]
        path = folder / run.name(req)
        inputs.guard(path)
        require(
            r["exit"] == 3 and "UNRECOVERABLE core 1 " in (path / "run.log").read_text(),
            "wrong stop",
        )
        g, *_ = verify(root, sid)
        jac = chart.nodal(g)[..., 0]
        f = np.fromfile(path / "failure.f64", "<f8").reshape(2, 36, 16, 24, 8, 4)
        require(np.isfinite(f).all() and positive(f[:, 1:]).all(), "unexpected failures")
        raw = f[:, 0].transpose(1, 2, 0, 3, 4).reshape(-1, 2, 8, 4)
        j = jac[0].repeat(24, axis=0)
        v = E @ raw
        weights = (j @ reference.HATS).reshape(-1, 4, 2)
        reserve = np.min(v[..., 0], axis=1).reshape(-1, 4, 2)
        common = (weights * reserve).sum(-1) / weights.sum(-1)
        require(common.min() > 0 and positive(v[:, :, 1::2]).all(), "line feasibility")
        for vertex in (False, True):
            inputs.guard(path, exe, dest)
            checks = []
            logs = []
            after = []
            for (record, c), a, w in zip(evaluate(exe, raw, j, vertex), raw, j, strict=True):
                checks.append(check(a, c, w, vertex))
                logs.append(record)
                after.append(c)
            out = np.stack(after)
            values = np.array(logs)
            diff = np.zeros((36, 16, 24, 8))
            diff[0] = (np.diff(out[..., 0], axis=1) - np.diff(raw[..., 0], axis=1)).reshape(
                16, 24, 8
            )
            field = reference.real_corners(jac, chart.polarization(g), diff) @ reference.HATS
            error, conservation, charge = np.max(checks, axis=0)
            moved = (np.abs(out - raw) * j[:, None, :, None]).sum(axis=(0, 1, 2)) / 2
            total = (raw * j[:, None, :, None]).sum(axis=(0, 1, 2))
            lines, mass, energy, joint, gauss = values[:, :5].sum(0).astype(int)
            require(
                gauss == (~positive(raw)).sum() and abs(field).max() < 1.0e-10, "incorrect field"
            )
            results.append(
                {
                    "run": sid,
                    "arm": arm,
                    "scheme": "V" if vertex else "G",
                    "cells": len(j),
                    "bad_nodes": gauss,
                    "bad_vertices": int((~positive(v)).sum()),
                    "bad_density": int((v[..., 0] <= 0).sum()),
                    "min_common": common.min(),
                    "corrected_cells": int((values[:, 0] > 0).sum()),
                    "lines": lines,
                    "shared": mass,
                    "energy": energy,
                    "joint": joint,
                    "post_bad_nodes": int((~positive(out)).sum()),
                    "post_bad_vertices": int((~positive(E @ out)).sum()),
                    "retained": values[:, 5].min(),
                    "mass_fraction": moved[0] / total[0],
                    "energy_fraction": moved[2] / total[2],
                    "oracle": error,
                    "line_error": conservation,
                    "charge_error": charge,
                    "delta_phi_V": abs(field).max() * 100,
                }
            )
    response.output(dest, {"static": results})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
