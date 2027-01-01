"""Static audit of the actual declined proposals. No failed state is recycled."""

import numpy as np

from gyrofluid.geometric.reference import HATS
from gyrofluid.inner import audit, oracle, static
from gyrofluid.positive.oracle import positive
from gyrofluid.spatial.score import require


def minimum(a):
    n, m, h, p = np.moveaxis(a, -1, 0)
    return min(n.min(), p.min(), (h - p - 0.5 * m * m / n).min())


def witness(raw, j, *, vertices, block):
    """Interior witness holding each radial sum (block=2) or only cell sums (8).

    This is a feasibility question. Even if the incoming Gauss density failed
    the solver's mandatory screen, test algebraic feasibility separately.
    """
    require(block in (2, 8) and raw.shape == (2, 8, 4), "witness layout")
    before = static.E @ raw if vertices else raw
    w = j @ HATS if vertices else j
    require((w > 0).all(), "negative weights")
    a = before.copy()
    for i in range(0, 8, block):
        part = a[:, i : i + block]
        weight = w[i : i + block]
        if positive(part).all():
            continue
        n = part[:, :, 0]
        c = np.min(n, axis=0)
        mean = np.average(c, weights=weight)
        total = weight @ part
        if not (mean > 0 and positive(total).all()):
            return None
        if c.min() <= 0:
            b = mean / (mean - c.min())
            n += (1 - 0.5 * b) * (mean - c)
        require(n.min() > 0, "inaccurate shared correction")
        for s, row in enumerate(part):
            if positive(row).all():
                continue
            base = row.copy()
            res = weight @ oracle._q(row)
            if (row[:, 3] > 0).all() and res > 0:
                base[:, 2] = (
                    row[:, 3] + 0.5 * row[:, 1] ** 2 / row[:, 0] + row[:, 0] * (res / total[s, 0])
                )
            else:
                base[:, 1:] = row[:, :1] * (total[s, 1:] / total[s, 0])
            require(positive(base).all(), "invalid anchor")
            b = oracle._fraction(base, row)
            row[:] = base + 0.5 * b * (row - base)
    out = raw + HATS @ (a - before) if vertices else a
    v = static.E @ out if vertices else out
    require(positive(v).all() and positive(out).all(), "witness not strictly positive")
    change = ((v - before) * w[None, :, None]).reshape(2, -1, block, 4).sum(axis=2)
    mag = (abs(before) * w[None, :, None]).reshape(2, -1, block, 4).sum(axis=(2, 3))
    err = np.max(abs(change).sum(axis=2) / mag)
    charge = abs((out[1, :, 0] - out[0, :, 0]) - (raw[1, :, 0] - raw[0, :, 0])).max()
    require(err < 1e-12 and charge < 1e-12, "inaccurate witness")
    return out, err, charge, minimum(v)


def measure(lane, jac):
    raw = (
        np.fromfile(lane.path / "failure.f64", "<f8")
        .reshape(audit.SHAPE)[:, 0]
        .transpose(1, 2, 0, 3, 4)
    )
    require(lane.stop is not None and np.isfinite(raw).all(), "expected raw proposal")
    site = (lane.stop["z"], lane.stop["y"]) if lane.stop["x"] == 0 else None
    for scheme in ("G", "V"):
        vertices = scheme == "V"
        for block in (2, 8):
            row = {
                "domain": scheme,
                "block": block,
                "cells": 0,
                "raw_bad_cells": 0,
                "input_bad_cells": 0,
                "no_common": 0,
                "bad_thermal": 0,
                "infeasible": 0,
                "witnesses": 0,
                "analytic_rejects": 0 if block == 2 else None,
                "min_margin": None,
                "line_error": 0.0,
                "charge_error": 0.0,
                "mass_fraction": None,
                "energy_fraction": None,
                "site_witness": None,
                "site_analytic": None,
                "site_common_min": None,
                "site_total_margin": None,
                "site_margin": None,
                "site_largest_change": None,
            }
            moved = np.zeros(4)
            total = np.zeros(4)
            for loc in np.ndindex(16, 24):
                u = raw[loc]
                j = jac[0, loc[0]]
                w = j @ HATS if vertices else j
                a = static.E @ u if vertices else u
                row["cells"] += 1
                row["raw_bad_cells"] += int(not positive(a).all())
                input_ok = u[..., 0].min() > 0
                row["input_bad_cells"] += int(not input_ok)
                common = (w * a[..., 0].min(0)).reshape(-1, block).sum(-1) / w.reshape(
                    -1, block
                ).sum(-1)
                sums = (w[None, :, None] * a).reshape(2, -1, block, 4).sum(2)
                masses = common.min() > 0
                thermal = positive(sums).all()
                row["no_common"] += int(not masses)
                row["bad_thermal"] += int(not thermal)
                row["infeasible"] += int(not (masses and thermal))
                if block == 2 and input_ok:
                    try:
                        oracle.project(u, j, vertices=vertices)
                        ok = True
                    except ValueError:
                        ok = False
                    row["analytic_rejects"] += int(not ok)
                    if loc == site:
                        row["site_analytic"] = int(ok)
                result = witness(u, j, vertices=vertices, block=block)
                require((result is not None) == bool(masses and thermal), "witness classification")
                if loc == site:
                    row["site_witness"] = int(result is not None)
                    row["site_common_min"] = common.min()
                    if sums[..., 0].min() > 0:
                        row["site_total_margin"] = minimum(
                            sums / w.reshape(-1, block).sum(-1)[None, :, None]
                        )
                if result is None:
                    continue
                out, err, charge, margin = result
                row["witnesses"] += 1
                row["line_error"] = max(err, row["line_error"])
                row["charge_error"] = max(charge, row["charge_error"])
                row["min_margin"] = (
                    margin if row["min_margin"] is None else min(row["min_margin"], margin)
                )
                moved += (0.5 * abs(out - u) * j[None, :, None]).sum((0, 1))
                total += (u * j[None, :, None]).sum((0, 1))
                if loc == site:
                    row["site_margin"] = margin
                    row["site_largest_change"] = np.max(abs(out - u)) / np.max(abs(u))
            if row["witnesses"] == row["cells"]:
                row["mass_fraction"] = moved[0] / total[0]
                row["energy_fraction"] = moved[2] / total[2]
            yield row
