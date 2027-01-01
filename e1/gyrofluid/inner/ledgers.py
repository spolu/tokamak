"""Reconcile the inner pass, outer pass, and the uncommitted part of a refused RK step."""

import math

import numpy as np

from gyrofluid.inner import static
from gyrofluid.positive import ledger
from gyrofluid.spatial.score import require

COUNT = ("cells", "touched", "lines", "shared", "energy", "joint", "gauss_bad")
MOVES = ("moved_n", "moved_m", "moved_h", "moved_p")
ERRORS = ("line_error", "charge_error", "cell_error")
INTS = ("phase", "accepted", *COUNT, "first", "cell")
REAL = ("beta", *ERRORS, "min_raw", "min_fixed", *MOVES)
GRID = 16 * 24


def parse(line):
    tag, *values = line.split()
    require(tag == "RADIAL" and len(values) == len(INTS) + len(REAL), "radial ledger")
    entry = dict(zip(INTS, map(int, values[: len(INTS)]), strict=True))
    for key, v in zip(REAL, values[len(INTS) :], strict=True):
        x = float(v)
        if not math.isfinite(x):
            require(not entry["cells"] and key.startswith("min_") and x == math.inf, "empty ledger")
            x = None
        entry[key] = x
    return entry


def validate(r, scheme, it):
    require(r["accepted"] in (0, 1) and 1 <= r["phase"] <= 3, "RK phase")
    require(all(r[k] >= 0 for k in (*COUNT, *MOVES)), "radial sign")
    require(all(0 <= r[k] < 1e-12 for k in ERRORS), "radial conservation")
    # pressure() first verifies the anchor, then bisects 42 times starting
    # at lo=0. If every positive trial fails, retain(0) is exactly zero.
    require(
        0 < r["beta"] <= 1 or (r["beta"] == 0 and r["energy"] + r["joint"] > 0),
        "retained fraction",
    )
    require(r["min_fixed"] > 0 if r["cells"] else r["min_fixed"] is None, "unrepaired Gauss state")
    require(
        r["touched"] <= r["cells"] and r["touched"] <= r["lines"] <= 4 * r["touched"],
        "radial cells",
    )
    require(
        r["lines"] <= r["energy"] + r["joint"] + r["shared"]
        and r["energy"] + r["joint"] <= 2 * r["lines"]
        and r["shared"] <= r["lines"],
        "line actions",
    )
    require(r["gauss_bad"] <= 4 * r["lines"], "Gauss count")
    if r["touched"]:
        require(
            0 <= r["cell"] < GRID and (0 <= r["first"] < it if r["accepted"] else r["first"] == it),
            "first inner event",
        )
    else:
        require(r["first"] == r["cell"] == -1 and not any(r[k] for k in MOVES), "untouched")
    if scheme == "G":
        require(not r["shared"] and r["lines"] <= r["gauss_bad"], "G changed valid nodes")
    # The B/P interior blend acts on both species and all four moments
    # even when the first (nominal) repair only moved energy.
    if scheme in ("G", "V") and not r["shared"]:
        require(r["moved_n"] == 0, "spurious mass transfer")
    if scheme in ("G", "V") and not r["joint"]:
        require(r["moved_m"] == r["moved_p"] == 0, "spurious pressure or momentum transfer")


def radial(log, scheme, it, stop, jac, scale, number, *, projection=None):
    require(
        scheme in ("G", "V", "B", "P") and (projection is not None) == (scheme in ("B", "P")),
        "wrong correction checker",
    )
    records = [parse(s) for s in log.splitlines() if s.startswith("RADIAL ")]
    last = stop["stage"] if stop else 0
    expected = {(i, 1): it * GRID for i in range(1, 4)} | {(i, 0): GRID for i in range(1, last + 1)}
    if stop and stop["reason"] == "radial":
        expected[last, 0] = stop["z"] * 24 + stop["y"]
    require(
        len(records) == len(expected)
        and {(r["phase"], r["accepted"]): r["cells"] for r in records} == expected,
        "partial radial step",
    )
    for r in records:
        validate(r, scheme, it)
    examples = []
    for line in log.splitlines():
        if not line.startswith("EXAMPLE "):
            continue
        _, kind, step, phase, loc, *values = line.split()
        kind, step, phase, loc = map(int, (kind, step, phase, loc))
        z, y = divmod(loc, 24)
        require(
            0 <= kind <= 3 and 0 <= z < 16 and 0 <= step <= it and 1 <= phase <= 3, "example index"
        )
        ev = ("shared", "energy", "joint", "gauss_bad")[kind]
        (bucket,) = [r for r in records if r["phase"] == phase and r["accepted"] == int(step < it)]
        require(
            bucket[ev] > 0 and bucket["first"] <= step and (step < it or loc < bucket["cells"]),
            "example coverage",
        )
        raw, out = np.array(values, float).reshape(2, 2, 8, 4)
        if projection is not None:
            diff, err, charge = projection(raw, out, jac[0, z])
        else:
            diff, err, charge = static.check(raw, out, jac[0, z], scheme == "V")
        examples.append(
            {
                "event": ev,
                "step": step,
                "phase": phase,
                "accepted": int(step < it),
                "z": z,
                "y": y,
                "oracle": diff,
                "line": err,
                "charge": charge,
            }
        )
    require(
        sorted(r["event"] for r in examples)
        == sorted(
            k for k in ("shared", "energy", "joint", "gauss_bad") if any(r[k] for r in records)
        ),
        "missing radial witness",
    )
    a = [r for r in records if r["accepted"]]
    summary = {k: sum(r[k] for r in a) for k in COUNT}
    for k in MOVES:
        value = sum(r[k] * ledger.WEIGHTS[r["phase"] - 1] for r in a)
        summary[k] = value / ({"moved_n": number, "moved_m": 1}.get(k, scale))
    for k in ERRORS:
        summary[k] = max(r[k] for r in a)
    for k in ("min_raw", "min_fixed", "beta"):
        summary[k] = min((r[k] for r in a if r[k] is not None), default=None)
    first = min(
        ((r["first"], r["phase"], r["cell"]) for r in a if r["touched"]), default=(None, None, None)
    )
    summary.update(zip(("first", "phase", "cell"), first, strict=True))
    return records, summary, examples


def outer(log, it, stop, jac, scale):
    # During an inner refusal the second pass has not started for that stage.
    if not stop or stop["reason"] != "radial":
        records, _ = ledger.read(log, 4, 24, it, stop is None, jac, stop)
    else:
        records = [
            ledger.parse(s) for s in log.splitlines() if s.startswith(("ACCEPTED ", "DECLINED "))
        ]
        expected = {(i, s, 1): it * 36 * GRID for i in range(1, 4) for s in range(2)}
        expected.update({(i, s, 0): 36 * GRID for i in range(1, stop["stage"]) for s in range(2)})
        require(
            len(records) == len(expected)
            and {(r["phase"], r["s"], r["accepted"]): r["cells"] for r in records} == expected,
            "unexpected parent filter after x0 rejection",
        )
        for r in records:
            ledger.verify(r, 4, 24, it)
        witnesses = [
            ledger.witness(s, 4, 24, jac) for s in log.splitlines() if s.startswith("WITNESS ")
        ]
        require(
            {(r["s"], r["tier"]) for r in witnesses}
            == {(r["s"], k) for r in records for k in ledger.TIERS if r[k]},
            "outer examples",
        )
    return records, ledger.activity(records, scale)


def history(trace, steps, it, inner, other):
    """Use accepted-stage history only. Both original screens include x0."""
    counters = {k: inner[k] for k in ("touched", "shared", "energy", "joint", "gauss_bad")}
    counters.update(
        mass_rel=inner["moved_n"],
        energy_rel=inner["moved_h"],
        stage_corners=other["corner"],
        stage_active=other["active"],
        moved=other["moved"],
        exchange=other["exchange"],
    )
    for key, total in counters.items():
        seq = trace[key]
        require(
            seq[0] == 0 and (np.diff(seq) >= 0).all() and seq[-1] <= total + 1e-12,
            "nonmonotone " + key,
        )
        if it % steps == 0:
            np.testing.assert_allclose(seq[-1], total, rtol=1.0e-12, atol=1.0e-12)
    for k, first in [
        ("touched", inner["first"]),
        ("stage_corners", other["strict_step"]),
        ("stage_active", other["hybrid_step"]),
    ]:
        np.testing.assert_array_equal(
            trace[k] > 0, trace["step"] > (it if first is None else first)
        )
    return tuple(
        np.logical_not(np.logical_or.accumulate((trace[a] > 0) | (trace[b] > 0) | (trace[c] > 0)))
        for a, b, c in (
            ("stage_corners", "corners", "faces"),
            ("stage_active", "active_corners", "active_faces"),
        )
    )
