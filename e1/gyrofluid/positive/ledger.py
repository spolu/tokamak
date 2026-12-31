"""Verify limiter records. No states are projected or changed during scoring."""

import math
from collections import Counter

import numpy as np

from gyrofluid.positive import oracle, static
from gyrofluid.spatial.score import require

EVENTS = (
    "raw_corner",
    "raw_active",
    "raw_gram",
    "proposal_bad",
    "corner",
    "active",
    "mixed",
    "energy",
    "joint",
    "exchange",
    "third",
)
TIERS = ("mixed", "energy", "joint", "exchange")
IMPULSES = ("moved", "abs_m", "abs_p", "signed_p", "abs_p_net", "raw30", "raw11", "abs30", "abs11")
WEIGHTS = (1 / 6, 2 / 3, 1)
COUNTS = (
    "s",
    "phase",
    "cells",
    "density_bad",
    "density_active_bad",
    "undefined_gram",
    "inner",
    "core",
)
MINS = ("raw_min_n", "raw_min_t", "raw_min_h", "min_n", "min_t", "min_h")
METRICS = ("defect", "margin_error", "retained", "max_radius", "alpha")


def parse(line):
    tokens = line.split()
    require(tokens[0] in ("ACCEPTED", "DECLINED"), "stage tag")
    result = {"accepted": int(tokens[0] == "ACCEPTED")}
    integers = {*COUNTS, *[e + t for e in EVENTS for t in ("", "_step", "_cell")]}
    floating = {*IMPULSES, *MINS, *METRICS}
    for pair in tokens[1:]:
        key, v = pair.split("=")
        require(key not in result and key in integers | floating, "unknown ledger key")
        result[key] = int(v) if key in integers else float(v)
        if not math.isfinite(result[key]):
            require(key in MINS and v == "inf" and not result["cells"], "empty ledger")
            result[key] = None
    require(result.keys() == integers | floating | {"accepted"}, "missing fields")
    return result


def verify(r, width, ny, it):
    count = 36 * ny * 16
    require(r["s"] in (0, 1) and r["phase"] in (1, 2, 3), "stage index")
    require(0 <= r["cells"] <= count * (it if r["accepted"] else 1), "cell counts")
    if r["accepted"]:
        require(r["cells"] == count * it, "missing RK stage")
    for key in EVENTS:
        n, step, cell = (r[key + k] for k in ("", "_step", "_cell"))
        require(n >= 0, "negative counts")
        if not n:
            require((step, cell) == (-1, -1), "spurious first event")
        else:
            require(
                0 <= cell < count and (0 <= step < it if r["accepted"] else step == it),
                "first event",
            )
            if key in TIERS:
                require(cell // (ny * 16) >= 11, "low moments modified inside core")
    if r["cells"]:
        require(min(r[k] for k in MINS[3:]) > 0, "nonpositive corrected node")
    require(0 <= r["defect"] < 1.0e-12 and 0 <= r["margin_error"] < 1.0e-12, "local conservation")
    require(0 < r["alpha"] <= 1 and 0 <= r["retained"] <= 1, "contraction range")
    require(0 <= r["inner"] <= r["core"] <= r["third"], "third count")
    if width == 4:
        require(
            not any(
                r[k]
                for k in (
                    "third",
                    "raw_gram",
                    "undefined_gram",
                    "max_radius",
                    "raw30",
                    "raw11",
                    "abs30",
                    "abs11",
                )
            ),
            "four moments acquired heat flux",
        )
    require(0 <= r["density_active_bad"] <= r["density_bad"], "density counts")
    require(r["raw_active"] <= r["raw_corner"] and r["active"] <= r["corner"], "trace ordering")
    if r["accepted"]:
        require(
            r["density_bad"] <= r["corner"] <= r["raw_corner"] <= r["cells"],
            "full corner accounting",
        )
        require(
            r["density_active_bad"] <= r["active"] <= r["raw_active"], "active corner accounting"
        )
        repairs = sum(r[k] for k in TIERS)
        require(r["raw_min_n"] == r["min_n"], "Gauss density changed")
        require(
            r["corner"] - r["density_bad"] == r["active"] - r["density_active_bad"],
            "trace identity",
        )
        require(
            r["raw_corner"] - r["corner"] <= repairs <= r["raw_corner"]
            and r["proposal_bad"] <= repairs,
            "repair accounting",
        )
        if width == 6:
            require(
                r["proposal_bad"] <= r["undefined_gram"] <= 8 * r["proposal_bad"],
                "undefined Gram count",
            )
        require(
            r["raw_gram"] + r["undefined_gram"] <= 8 * r["cells"] and r["third"] <= 8 * r["cells"],
            "third accounting",
        )
    for raw, ab in [("signed_p", "abs_p_net"), ("raw30", "abs30"), ("raw11", "abs11")]:
        require(abs(r[raw]) <= r[ab] + 1.0e-12, "signed impulse")
    require(
        r["abs_p_net"] <= r["abs_p"] + 1.0e-12 and (r["exchange"] or not r["abs_p_net"]),
        "pressure exchange",
    )
    require(not r["third"] or r["alpha"] < 1.0, "third projection")


def first(records, events):
    candidates = [
        (v[k + "_step"], v["phase"], v["s"], v[k + "_cell"], k)
        for v in records
        for k in events
        if v[k]
    ]
    return min(candidates) if candidates else None


def contraction(before, after):
    """Use the corrected velocity and temperatures for both third-moment pairs."""
    n, u, t, h = oracle.primitive(after).T
    center = np.column_stack([n * u * (u * u + 3 * t), after[:, 3] * u])
    old = before[:, 4:] - center
    new = after[:, 4:] - center
    scale = np.column_stack([np.sqrt(2 * t) * n * t, n * h * np.sqrt(t)])
    norm = np.linalg.norm(old / scale, axis=1)
    final = np.linalg.norm(new / scale, axis=1)
    changed = np.any(before[:, 4:] != after[:, 4:], axis=1)
    require(
        np.max(final) <= 1 + 1.0e-9 and np.all(norm[changed] >= 1 - 1.0e-9),
        "unnecessary or invalid cap",
    )
    if changed.any():
        radii = 0.99 * 0.5 ** np.arange(4)
        radius = radii[abs(final[changed, None] - radii).argmin(axis=1)]
        factor = radius / norm[changed]
        np.testing.assert_allclose(
            new[changed] / scale[changed],
            factor[:, None] * (old[changed] / scale[changed]),
            rtol=2.0e-8,
            atol=2.0e-9,
        )
    return int(changed.sum())


def witness(line, width, ny, j):
    _, tier, s, step, phase, loc, domain, *values = line.split()
    tier, s, step, phase, loc, domain = map(int, (tier, s, step, phase, loc, domain))
    x, z, y = map(int, np.unravel_index(loc, (36, 16, ny)))
    raw, changed = np.array(values, float).reshape(8, 2, width).transpose(1, 0, 2)
    require(1 <= tier <= 5 and s in (0, 1) and phase in (1, 2, 3), "witness tag")
    require(np.isfinite(changed).all() and np.isfinite(raw).all(), "witness finite")
    weight = j[x, z]
    np.testing.assert_array_equal(raw[:, 0], changed[:, 0])
    diff = weight[:, None] * (changed[:, :4] - raw[:, :4])
    scale = np.sum(abs(raw[:, :4]) * weight[:, None])
    require(np.max(abs(diff[:, :3].sum(0))) <= 1.0e-12 * scale, "witness budgets")
    count = contraction(raw, changed) if width == 6 else 0
    if tier == 5:
        require(width == 6 and count > 0, "third witness")
        require(
            oracle.positive(changed).all() and np.max(oracle.ellipse(changed)) <= 1.0 + 1.0e-10,
            "Gram witness",
        )
        margin = None
        residual = None
    else:
        ref = static.check(raw, weight, domain, tier, changed)
        margin = ref.margin
        residual = ref.residual
    delta = np.max(abs(diff.sum(axis=0)[:3])) / scale
    return {
        "tier": (*TIERS, "third")[tier - 1],
        "capped_nodes": count,
        "s": s,
        "step": step,
        "phase": phase,
        "x": x,
        "z": z,
        "y": y,
        "domain": static.DOMAINS[domain],
        "lp_margin": margin,
        "lp_residual": residual,
        "defect": delta,
    }


def schedule(saved, it):
    expected = [s for s in (0, 1, 5, *range(50, it + 1, 50)) if s <= it]
    require(list(saved) == expected, "saved prefix does not reach the last scheduled state")


def provenance(lines, records, ny, it, stop):
    """Only treat failures inside the proposal filter as raw stage arrays."""
    raw = [s for s in lines if s.startswith("UNRECOVERABLE ")]
    failures = [s for s in lines if s.startswith("STOP ")]
    declined = {(r["phase"], r["s"]): r["cells"] for r in records if not r["accepted"]}
    phase = [s for s in lines if s.startswith("PROPOSING ")]
    if stop is None:
        require(
            not raw and not failures and not declined and phase == ["PROPOSING 0"],
            "spurious failure",
        )
        return
    require(phase == ["PROPOSING 1"] and len(failures) == 1, "not a raw proposal stop")
    _, step, stage, reason, s, node, *_ = failures[0].split()
    step, stage, s, node = map(int, (step, stage, s, node))
    require(
        (step, stage, reason) == (it, stop["stage"], stop["reason"]) and stage in (1, 2, 3),
        "failed update",
    )
    cell, b = divmod(node, 8)
    x, z, y = map(int, np.unravel_index(cell, (36, 16, ny)))
    require(
        (x, z, y, b) == tuple(stop[v] for v in ("x", "z", "y", "node"))
        and s == int(stop["species"] == "ion")
        and s in (0, 1),
        "recorded failure site",
    )
    if reason in ("node", "trace"):
        require(len(raw) == 1, "missing rejection kind")
        _, cause, who, where = raw[0].split()
        require((int(who), int(where)) == (s, cell), "rejection site")
        require(
            cause in (("input", "mean") if x >= 11 else ("input", "core"))
            if reason == "node"
            else cause == "trace",
            "rejection kind",
        )
        if cause == "input":
            require(
                stop["density"] <= 0
                or not np.isfinite([stop[k] for k in ("density", "u", "Tpar", "Tperp")]).all(),
                "input rejection",
            )
    else:
        require(reason in ("third", "projection") and not raw, "unknown stop kind")
        cause = reason
    expected = {
        (k, a): 36 * 16 * ny for k in range(1, stage + 1) for a in range(2) if (k, a) < (stage, s)
    }
    expected[(stage, s)] = cell + int(reason in ("third", "projection"))
    require(declined == expected, "partial iteration prefix")
    stop["cause"] = cause


def read(log, width, ny, it, done, j, stop=None):
    records = [parse(s) for s in log.splitlines() if s.startswith(("ACCEPTED ", "DECLINED "))]
    flags = [s for s in log.splitlines() if s.startswith("PROPOSING ")]
    require(len(flags) == 1 and flags[0] in ("PROPOSING 0", "PROPOSING 1"), "candidate status")
    require(not done or flags == ["PROPOSING 0"], "completed proposal")
    keys = Counter((r["s"], r["phase"], r["accepted"]) for r in records)
    require(
        all(v == 1 for v in keys.values())
        and all((s, k, 1) in keys for s in range(2) for k in (1, 2, 3)),
        "cohort",
    )
    for r in records:
        verify(r, width, ny, it)
    require(done == (stop is None), "failure record required")
    provenance(log.splitlines(), records, ny, it, stop)
    witnesses = [witness(s, width, ny, j) for s in log.splitlines() if s.startswith("WITNESS ")]
    expected = {(r["s"], k) for r in records for k in (*TIERS, "third") if r[k]}
    require(
        expected == {(r["s"], r["tier"]) for r in witnesses} and len(expected) == len(witnesses),
        "missing example",
    )
    for w in witnesses:
        w["accepted"] = int(w["step"] < it)
        event = first([v for v in records if v["s"] == w["s"]], (w["tier"],))
        location = (w["x"] * 16 + w["z"]) * ny + w["y"]
        require(event[:4] == (w["step"], w["phase"], w["s"], location), "first example identity")
    return records, witnesses


def activity(records, initial):
    a = [r for r in records if r["accepted"]]
    out = {
        k: sum(r[k] for r in a)
        for k in (
            *EVENTS,
            "inner",
            "core",
            "density_bad",
            "density_active_bad",
            "undefined_gram",
            "cells",
        )
    }
    for k in IMPULSES:
        scale = initial if k in ("moved", "abs_p", "signed_p", "abs_p_net") else 1.0
        out[k] = sum(WEIGHTS[r["phase"] - 1] * r[k] for r in a) / scale
    for k in ("alpha", "retained", *MINS):
        val = [r[k] for r in a if r[k] is not None]
        out[k] = min(val) if val else None
    for k in ("max_radius", "defect", "margin_error"):
        out[k] = max(r[k] for r in a)
    for name, events in [
        ("change", (*TIERS, "third")),
        ("low", TIERS),
        ("gram", ("third",)),
        ("transfer", ("exchange",)),
        ("strict", ("corner",)),
        ("hybrid", ("active",)),
        ("bad", ("proposal_bad",)),
    ]:
        e = first(a, events)
        for i, k in enumerate(("step", "phase", "s", "cell", "kind")):
            out[name + "_" + k] = e[i] if e else None
    return out
