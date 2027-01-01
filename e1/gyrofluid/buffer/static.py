"""Independent margin checks at every prior V refusal, not just the first failing node."""

from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.geometric import chart, reference
from gyrofluid.inner import audit, oracle, reserve, run, static
from gyrofluid.ladder.cases import verify
from gyrofluid.positive.oracle import positive
from gyrofluid.spatial.score import require


def check(raw, out, j):
    trial = []
    reserve.buffer(raw, j, collect=trial)
    err = np.max(abs(out - trial[0])) / np.max(abs(raw))
    v = static.E @ out
    require(
        positive(out).all() and positive(v).all() and positive(oracle._E @ out).all(), "projection"
    )
    w = j @ reference.HATS
    before = static.E @ raw
    delta = ((v - before) * w[:, None]).reshape(2, 4, 2, 4).sum(axis=2)
    scale = (abs(before) * w[:, None]).reshape(2, 4, 2, 4).sum(axis=(2, 3))
    line = (abs(delta).sum(axis=2) / scale).max()
    charge = abs((out[1, :, 0] - out[0, :, 0]) - (raw[1, :, 0] - raw[0, :, 0])).max()
    require(charge < 1e-12 and line < 1e-12, "invariant")
    if positive(before).all():
        np.testing.assert_array_equal(out, raw)
    return err, line, charge


def measure(root, prior, inner, exe, dest):
    inputs.guard(root, prior, inner, exe, dest)
    base, _, receipts = audit.archive(root, prior, inner)
    rows = []
    for req, r in receipts.items():
        if req[3] != "V":
            continue
        folder = base / run.name(req)
        inputs.guard(folder, exe, dest)
        log = (folder / "run.log").read_text()
        require(
            r["exit"] == 3 and "PROPOSING 1" in log and "INNER_FAIL roundtrip 1 " in log,
            "prior refusal",
        )
        raw = (
            np.fromfile(folder / "failure.f64", "<f8")
            .reshape(audit.SHAPE)[:, 0]
            .transpose(1, 2, 0, 3, 4)
            .reshape(-1, 2, 8, 4)
        )
        g = verify(root, req[0])[0]
        jac = chart.nodal(g)[..., 0]
        j = jac[0].repeat(24, axis=0)
        ledger = []
        checks = []
        output = []
        for a, w, (v, b) in zip(raw, j, static.evaluate(exe, raw, j, 2), strict=True):
            checks.append(check(a, b, w))
            ledger.append(v)
            output.append(b)
        x = np.stack(output)
        diff = np.zeros((36, 16, 24, 8))
        diff[0] = (np.diff(x[..., 0], axis=1) - np.diff(raw[..., 0], axis=1)).reshape(16, 24, 8)
        voltage = 100 * np.max(
            abs(reference.real_corners(jac, chart.polarization(g), diff) @ reference.HATS)
        )
        err, line, charge = np.max(checks, axis=0)
        records = np.asarray(ledger)
        require(not records[:, 4].sum() and voltage < 1e-8, "Gauss or potential")
        rows.append(
            {
                "run": req[0],
                "arm": req[1],
                "sub": req[4],
                "cells": len(x),
                "touched": int((records[:, 0] > 0).sum()),
                "lines": int(records[:, 0].sum()),
                "min_Q": oracle._q(static.E @ x).min(),
                "post_invalid": int((~positive(static.E @ x)).sum()),
                "oracle": err,
                "line_error": line,
                "charge_error": charge,
                "delta_phi_V": voltage,
            }
        )
    require(len(rows) == 8 and sum(r["touched"] for r in rows) == 607, "old sites")
    response.output(dest, {"static": rows})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
