"""Post hoc charge-preserving feasibility across all seven vertex block partitions."""

from pathlib import Path

import numpy as np

from gyrofluid import inputs, response
from gyrofluid.buffer import reduce, run
from gyrofluid.geometric.chart import nodal
from gyrofluid.geometric.reference import HATS
from gyrofluid.inner import audit, dynamics, static
from gyrofluid.ladder.cases import verify
from gyrofluid.positive.oracle import positive
from gyrofluid.spatial.score import require


def groups(mask):
    require(mask in range(1, 8), "partition")
    code = np.arange(8) & ~mask
    return np.stack([np.flatnonzero(code == k) for k in np.unique(code)])


def certificate(raw, j, mask):
    """One witness per feasible cell. Dimensions: cell,species,block,point,moment."""
    idx = groups(mask)
    v = static.E @ raw
    a = v[:, :, idx]
    w = (j @ HATS)[:, idx]
    require(w.min() > 0 and np.isfinite(a).all(), "invalid chart")
    scale = w.sum(axis=-1)
    total = (w[:, None, :, :, None] * a).sum(axis=-2)
    n, m, h, p = np.moveaxis(a, -1, 0)
    c = n.min(axis=1)
    avg = (w * c).sum(axis=-1) / scale
    common = avg > 0
    thermal = positive(total).all(1)
    feasible = (common & thermal).all(-1)
    energy = ((n > 0) & (p > 0)).all(axis=(1, 2, 3))
    q = h - p - m * m / (2 * np.where(n > 0, n, 1.0))
    energy &= ((w[:, None] * q).sum(-1) > 0).all(axis=(1, 2))
    valid = positive(a).all(axis=(1, 2, 3))
    require(
        not (energy & ~feasible).any() and not (valid & ~energy).any(), "inconsistent nested sets"
    )
    # Use the joint center for altered blocks. Hold positive density fixed;
    # where needed, give both species the same density correction.
    b = a[feasible].copy()
    change = ~positive(b).all(axis=(1, 3))
    shift = np.where(c.min(-1, keepdims=True) > 0, 0.0, avg[:, :, None] - c)
    density = n[feasible] + shift[feasible, None]
    low = total[feasible]
    center = density[..., None] * (low / low[..., :1])[:, :, :, None, :]
    b = np.where(change[:, None, :, None, None], center, b)
    fix = v[feasible].copy()
    fix[:, :, idx] = b
    base = raw[feasible]
    out = base + HATS @ (fix - v[feasible])
    trial = static.E @ out
    require(positive(out).all() and positive(trial).all(), "nonpositive center")
    res = ((trial - v[feasible])[:, :, idx] * w[feasible, None, :, :, None]).sum(axis=-2)
    den = (abs(a[feasible]) * w[feasible, None, :, :, None]).sum(axis=(-1, -2))
    err = (abs(res).sum(-1) / den).max(initial=0.0)
    delta = (out - base)[..., 0]
    charge = abs(delta[:, 0] - delta[:, 1]).max(initial=0.0)
    require(max(charge, err) < 1.0e-12, "invariant loss")
    return {
        "cells": len(raw),
        "valid": int(valid.sum()),
        "energy_only_possible": int(energy.sum()),
        "common_failed": int((~common.all(-1)).sum()),
        "total_failed": int((~thermal.all(-1)).sum()),
        "witnesses": int(feasible.sum()),
        "infeasible": int((~feasible).sum()),
        "residual": err,
        "charge": charge,
    }


def measure(root, job, dest):
    inputs.guard(root, job, dest, Path(__file__).parent)
    _, proof, folder = response.checked(job, {reduce.REV})
    require(proof["exit"] == 1, "different panel")
    tables = []
    for sid in run.TARGET:
        g = verify(root, sid)[0]
        j = nodal(g)[:11, :, :, 0]
        jac = np.broadcast_to(j[:, :, None, :], (11, 16, 24, 8)).reshape(-1, 8)
        for req in run.MAIN:
            if req[0] != sid:
                continue
            path = folder / run.name(req)
            inputs.guard(path)
            require("PROPOSING 1" in (path / "run.log").read_text(), "not a proposal")
            raw = (
                np.fromfile(path / "failure.f64", "<f8")
                .reshape(audit.SHAPE)[:, :11]
                .transpose(1, 2, 3, 0, 4, 5)
                .reshape(-1, 2, 8, 4)
            )
            x = np.arange(len(raw)) // 384
            site = ~positive(raw).all(axis=(1, 2))
            t = (
                ((static.E @ raw) * (jac @ HATS)[:, None, :, None])
                .reshape(-1, 2, 4, 2, 4)
                .sum(axis=3)
            )
            site |= (x == 0) & ~positive(t).all(axis=(1, 2))
            require(site.any(), "no immediate failure")
            for key, selected in [("site", site), ("x0", x == 0), ("x1_10", x > 0)]:
                for mask in range(1, 8):
                    inputs.guard(path, dest)
                    block = "".join(k for i, k in enumerate("xyz") if (1 << i) & mask)
                    tables.append(
                        dynamics.label(req)
                        | {"region": key, "block": block}
                        | certificate(raw[selected], jac[selected], mask)
                    )
    response.output(dest, {"blocks": tables})


if __name__ == "__main__":
    import sys

    measure(*map(Path, sys.argv[1:]))
