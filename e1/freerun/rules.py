"""Training-only calibration and the E3 eligibility and ranking contract."""

import csv
import json

import numpy as np
from e0 import floor, moment9, reference, review

from forecast.exports import SPLIT, cohort, digest
from forecast.panels import SCALE_FILE, SCALE_PIN

from .inputs import STEPS, endpoints

FLUX = ("Qe", "Qi", "Gammae", "Gammai")
POWER = tuple(k + "_rms" for k in floor.SIGNALS) + ("E_y", "E_t")
NEAR_ZERO = 1e-6
GRID_MARGIN = 2.0


def power_error(row, key):
    """Absolute log power ratio, symmetric in growth and decay. Zero is a failure."""

    def power(side):
        x = row[side][key]
        return np.sum(x) if key in ("E_y", "E_t") else x**2

    a, b = power("A"), power("B")
    if not (a > 0 and b > 0 and np.isfinite(a) and np.isfinite(b)):
        return None
    return float(abs(np.log(a) - np.log(b)))


def calibrate(rows):
    ids = tuple(c.sid for c in cohort("train32"))
    if tuple(rows) != ids or any(str(rows[i]["id"]) != i for i in ids):
        raise ValueError("Only the complete train32 panel can set E3 rules")
    if digest(SCALE_FILE) != SCALE_PIN:
        raise ValueError("Changed E0 calibration")
    frozen = json.loads(SCALE_FILE.read_bytes())["moment9"]
    cuts = {k: floor.moment_run(r) for k, r in rows.items()}
    limits = frozen["thresholds"]
    for key in floor.SIGNALS:
        squares = [
            floor.average(floor.centered(r[key][:STEPS], r["weight"]) ** 2, r["weight"])
            for r in cuts.values()
        ]
        np.testing.assert_allclose(3 * np.median(np.sqrt(squares), axis=0), limits[key], rtol=1e-12)
    pairs = {k: floor.pair(r, limits) for k, r in cuts.items()}
    for sid, pair in pairs.items():
        review.check_transport(cuts[sid], pair)
    scales = frozen["median_abs_flux_A"]
    tolerance = {}
    for region in reference.LOCATIONS:
        samples = [p[region] for p in pairs.values()]
        for k in FLUX:
            actual = np.median([abs(r["A"][k]) for r in samples])
            np.testing.assert_allclose(actual, scales[region][k], rtol=1e-12)
        tolerance[region] = {
            key: float(np.quantile([power_error(r, key) for r in samples], 0.9)) for key in POWER
        }
    worst = np.max([r["m9_nonpositive"] / r["m9_cell_count"] for r in rows.values()], axis=0)
    plane = [
        moment9.nonpositive(window).sum(axis=(0, 2, 3))
        for row in rows.values()
        for window in np.split(row["moment9"], 2)
    ]
    return {
        "thresholds": limits,
        "flux_scale": scales,
        "power_log_tolerance": tolerance,
        "grid_fraction_limit": (GRID_MARGIN * worst).tolist(),
        "plane_count_limit": np.max(plane, axis=0).tolist(),
        "reference": floor.aggregate(pairs, ids=ids),
    }


def variability(model, baseline, training):
    """Use E0's fallback. Drift/sampling flags accompany any descriptive ratio."""
    out = {}
    for region, metrics in baseline.items():
        out[region] = {}
        for key, base in metrics.items():
            pred = model[region][key]
            ref = training[region][key]
            a, c, t = (v["median_p90"] for v in (base, pred, ref))
            resolved = a is not None and c is not None and t is not None
            out[region][key] = {
                "baseline": base,
                "model": pred,
                "training": ref,
                "ratio": c[0] / a[0] if resolved and a[0] > NEAR_ZERO * t[0] else None,
                "inconclusive": not resolved
                or any(
                    r.get("inconclusive_pairs") or r.get("drift_pairs") for r in (base, pred, ref)
                ),
            }
    return out


def assess(outcomes, rules, *, reset, persistence):
    """No partial-panel selection. Both loss inputs refer to the matched full reset support."""
    cases = cohort("validation")
    if set(outcomes) != {c.sid for c in cases}:
        raise ValueError("Need one outcome for every validation run")
    if not (np.isfinite(reset) and np.isfinite(persistence) and min(reset, persistence) >= 0):
        raise ValueError("Bad reset scores")
    reasons = [] if reset < persistence else ["reset"]
    if any(row["failures"] for row in outcomes.values()):
        return {"eligible": False, "reasons": reasons + ["stability"], "score": None}
    pairs = {k: row["pair"] for k, row in outcomes.items()}
    power = {}
    for reg in reference.LOCATIONS:
        power[reg] = {}
        for key in POWER:
            errors = [power_error(p[reg], key) for p in pairs.values()]
            val = None if None in errors else float(np.median(errors))
            power[reg][key] = val
            if val is None or val > rules["power_log_tolerance"][reg][key]:
                reasons.append(f"{reg}/{key}")
    # Each signed mean has already been computed within its own window, before abs().
    scales = rules["flux_scale"]
    if any(not (0 < scales[r][k] < np.inf) for r in reference.LOCATIONS for k in FLUX):
        return {
            "eligible": False,
            "reasons": reasons + ["flux_scale"],
            "score": None,
            "power": power,
        }
    errors = {
        sid: np.mean([p[r]["delta"][k] / scales[r][k] for r in reference.LOCATIONS for k in FLUX])
        for sid, p in pairs.items()
    }
    if not np.isfinite(list(errors.values())).all():
        raise ValueError("Unresolved transport")
    groups = {
        g: float(np.mean([errors[c.sid] for c in cases if c.group == g]))
        for g in sorted({c.group for c in cases})
    }
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "power": power,
        "groups": groups,
        "score": None if reasons else float(np.mean([errors[c.sid] for c in cases])),
    }


def screen(panel, rules):
    """Join all 224 outcomes to the original full reset evaluations, never the first free lead."""
    entries = endpoints()
    ids = {c.sid for c in cohort("validation")}
    if set(panel) != set(entries) or any(set(rows) != ids for rows in panel.values()):
        raise ValueError("Incomplete checkpoint panel")
    root = SPLIT.parent / "results"
    reference_fit = json.loads((root / "E1/reference.json").read_bytes())
    if reference_fit["origins"]["validation_reset"] != 12144:
        raise ValueError("Changed reset support")
    persistence = reference_fit["validation"]["persistence_mse"]
    folders = {200000: "E2", 400000: "E2d/double", 1000000: "E2d/big"}
    resets = {}
    for budget, folder in folders.items():
        with (root / folder / "losses.csv").open() as f:
            for row in csv.DictReader(f):
                if row["scope"] == "full" and int(row["examples"]) == budget:
                    resets[budget, row["job"], int(row["step"])] = float(row["valid_loss"])
    results = {}
    for name, entry in entries.items():
        rows = panel[name]
        if any((row["checkpoint"], row["sid"]) != (name, sid) for sid, row in rows.items()):
            raise ValueError("Swapped replay results")
        mse = resets[entry["targets"], entry["job"], entry["step"]]
        results[name] = assess(rows, rules, reset=mse, persistence=persistence)
    eligible = [k for k, v in results.items() if v["eligible"]]
    order = sorted(eligible, key=lambda k: (results[k]["score"], k))
    groups = {c.group for c in cohort("validation")}
    disagreement = any(
        sorted(eligible, key=lambda k: (results[k]["groups"][g], k)) != order for g in groups
    )
    return {
        "results": results,
        "rank": order,
        "needs_cross_validation": disagreement,
        "finalists": None if disagreement else order[:2],
    }
