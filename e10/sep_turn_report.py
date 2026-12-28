"""E10-SEP-C: fixed comparison with both A controls, B contextual, C full turn."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
from forecast import exports

from e9.score import write

from . import sep_phase as phase
from . import sep_readout as analysis
from . import sep_turn as turn
from .sep import HERE
from .sep_health import summarize
from .sep_time import METRICS, SUPPORT, check
from .surface_check import load_csv

SCENARIOS = (*analysis.SCENARIOS, "turn")
MODES = ("k3", "k4", "k5")
SIDES = {"nt": phase.NT, "pt": phase.PT}
ARMS = set(product(SIDES, SCENARIOS))


def guard(root, receipts, dest):
    check(receipts / "panel.json", root, dest)
    check(root / "verified.json", HERE / "turn", dest)
    for p in (root, receipts, dest, HERE / "turn", HERE / "phase", Path("e10")):
        for folder in (p, *p.parents):
            if folder.is_symlink() or any(os.path.lexists(folder / k) for k in ("HOLD", "STOP")):
                raise RuntimeError("Hold or symlink")


def change(a0, a1, b, c, tolerance):
    if not np.isfinite([a0, a1, b, c, tolerance]).all() or tolerance <= 0:
        raise ValueError("Invalid comparison")
    a = (a0 + a1) / 2
    gap = abs(a0 - a1)
    lower = a - c > gap + tolerance
    return {
        "A0": a0,
        "A1": a1,
        "A": a,
        "B": b,
        "C": c,
        "change": c - a,
        "repeat_gap": gap,
        "lower": int(lower),
        "loss": int(a > 0 and lower),
        "smaller_absolute": int(abs(c) < abs(a)),
        "reversed": int(a > 0 > c),
    }


def contrasts(by_arm):
    """Average modes equally, not by their different numbers of available radial stencils."""
    if set(by_arm) != set(SCENARIOS):
        raise ValueError("Incomplete preference panel")
    for window, metric in product(analysis.WINDOWS, analysis.TOL):
        section = {}
        for region in ("closed", "open"):
            modes = np.array(
                [[by_arm[arm][window, metric, region][k] for arm in SCENARIOS] for k in MODES]
            )
            section[region] = np.vstack((modes, modes.mean(axis=0)))
        section["closed_minus_open"] = section["closed"] - section["open"]
        for region, values in section.items():
            for term, row in zip((*MODES, "P"), values, strict=True):
                yield {
                    "window": window,
                    "metric": metric,
                    "region": region,
                    "term": term,
                    **change(*row, analysis.TOL[metric]),
                }


def shaping(arms):
    if set(arms) != ARMS or any(
        v.shape != (34,) or not np.isfinite(v).all() for v in arms.values()
    ):
        raise ValueError("Invalid eight-arm profile panel")
    base = {k: v for k, v in arms.items() if k[1] != "turn"}
    full = arms["nt", "turn"] - arms["pt", "turn"]
    for row in analysis.contrasts(base):
        region = row["region"]
        c = full[analysis.REGIONS[region]].mean()
        yield {
            **{k: row[k] for k in ("region", "A_min", "A_mean", "A_max", "B")},
            "C": c,
            "change": c - row["A_mean"],
            "outside": int(c < row["A_min"] or c > row["A_max"]),
            "A_negative": row["A_negative"],
            "A_positive": row["A_positive"],
        }


def crossover(rows):
    """A missing control crossover is not a loss caused by C."""
    index = {(r["window"], r["support"], r["metric"], r["region"]): r for r in rows}
    for w, support, metric in product(analysis.WINDOWS, SUPPORT, METRICS):
        closed = index[w, support, metric, "closed"]
        opened = index[w, support, metric, "open"]
        a = closed["A_negative"] == opened["A_positive"] == 4
        b = closed["B"] < 0 < opened["B"]
        c = closed["C"] < 0 < opened["C"]
        yield {
            "window": w,
            "support": support,
            "metric": metric,
            "all_A": int(a),
            "B": int(b),
            "C": int(c),
            "retained": int(a and c),
            "lost": int(a and not c),
        }


def references():
    path = HERE / "phase"
    records = {
        (r["arm"], r["window"], r["metric"], r["region"]): r for r in load_csv(path / "records.csv")
    }
    radial = {
        (r["arm"], r["window"], r["support"], r["metric"], int(r["x"])): float(r["rate"])
        for r in load_csv(path / "radial.csv")
    }
    if len(records) != 144 or len(radial) != 9792:
        raise ValueError("Incomplete published controls")
    return records, radial


def require_controls(arm, coherence, profile, refs):
    records, radial = refs
    for (w, f, z), values in coherence.items():
        row = records[arm, w, f, z]
        np.testing.assert_allclose(
            [values[k] for k in MODES], [float(row[k]) for k in MODES], rtol=6e-9, atol=1e-10
        )
    for (w, p, f), v in profile.items():
        known = [radial[arm, w, p, f, x] for x in range(1, 35)]
        np.testing.assert_allclose(v, known, rtol=6e-9, atol=1e-10)


def case(arm, entry, geo, clock, refs):
    side, branch = arm.split("-")
    d = Path(entry["folder"])
    sid = SIDES[side]
    dg, history = analysis.load(d, sid, branch, clock, entry["pin"])
    data, values, health = analysis.reduce_case(dg, geo, sid, branch)
    if arm in turn.JOBS:
        # Six-point projection on the guest vs. direct four-point integration here.
        errors = np.array([r["trace_abc"] for r in history])
        if (
            errors.shape != (17, 3)
            or not np.isfinite(errors).all()
            or not np.all(errors[:, 2] < np.minimum(1e-6, errors[:, :2].min(axis=1)))
        ):
            raise ValueError("Invalid assigned trace")
        np.testing.assert_allclose(errors[:, 2], health["face"], atol=1e-12, rtol=1e-8)
        np.testing.assert_allclose(
            errors[:, :2].min(axis=1), health["opposite_face"], atol=1e-12, rtol=1e-8
        )
    else:
        require_controls(arm, data, values, refs)
    checks = [
        {
            "lead": i,
            "time_s": r["time_s"],
            "steps": r["steps"],
            "rhs": r["rhs"],
            "caps": r["limited"],
            **{k: v[i] for k, v in health.items()},
        }
        for i, r in enumerate(history)
    ]
    audit, species = summarize(arm, d, entry["pin"], clock, checks)
    return data, values, audit, species


def main(root, receipts, dest):
    guard(root, receipts, dest)
    proof = json.loads((root / "verified.json").read_bytes())
    if set(proof) != {s + "-" + b for s, b in ARMS}:
        raise ValueError("Expected eight arms")
    origins = json.loads((root / "origins.json").read_bytes())
    refs = references()
    audits, particles, parities, radial, shape = [], [], [], [], []
    profiles = {}
    for side, sid in SIDES.items():
        by_arm = {}
        (c,) = [q for q in exports.cohort("validation") if q.sid == sid]
        marker = receipts / c.prefix / exports.MARKER
        if exports.digest(marker) != origins[sid]["marker"]:
            raise ValueError("Changed geometry receipt")
        path = marker.parent / "core/geometry.npz"
        exports.verify_file(path, json.loads(marker.read_bytes())["objects"]["core/geometry.npz"])
        with np.load(path, allow_pickle=False) as rec:
            geo = dict(rec)
        clock = phase.clocks(sid, origins[sid])
        for branch in SCENARIOS:
            guard(root, receipts, dest)
            arm = side + "-" + branch
            data, values, audit, species = case(arm, proof[arm], geo, clock, refs)
            by_arm[branch] = data
            profiles[side, branch] = values
            audits.append(audit)
            particles.extend(species)
            for (w, p, f), v in values.items():
                radial.extend(
                    {"arm": arm, "window": w, "support": p, "metric": f, "x": x, "rate": u}
                    for x, u in enumerate(v, 1)
                )
        parities.extend({"side": side, **row} for row in contrasts(by_arm))
    for w, p, f in profiles["nt", "turn"]:
        samples = {k: v[w, p, f] for k, v in profiles.items()}
        shape.extend({"window": w, "support": p, "metric": f, **r} for r in shaping(samples))
    tables = {
        "audit": audits,
        "inventories": particles,
        "preference": parities,
        "radial": radial,
        "shaping": shape,
        "crossover": list(crossover(shape)),
    }
    guard(root, receipts, dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, rows in tables.items():
        write(dest / (name + ".csv"), rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "receipts", "dest"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
