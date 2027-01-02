"""Reduce verified local M222 ensemble evidence. No checkpoint or field access."""

import argparse
import os
from importlib import import_module
from itertools import combinations
from pathlib import Path

import m_ensemble
import numpy as np
from forecast import e5_run, exports
from forecast.e5_inputs import require
from freerun import e5_replay, startup_metrics

from results.E5 import scorecard, site_errors
from results.E5.grid.curves import load, read, write

trajectory = import_module("results.E5.e5-ensemble.trajectory")
replays = import_module("results.E5.m-overlap.replays")
power_tests = import_module("results.E5.m-fghi.replays").power_tests
CONTROLS = trajectory.CONTROLS
TRAJECTORIES = tuple(trajectory.ENSEMBLES)
AUTONOMOUS = m_ensemble.RUNS
MODELS = CONTROLS + TRAJECTORIES + AUTONOMOUS
STARTS = trajectory.FINAL
PROFILE_PREFIXES = tuple(f"{w}_{side}_" for w in site_errors.WINDOWS for side in "BC")


def guard(*paths):
    for path in paths:
        for root in (path.absolute(), *path.absolute().parents):
            for flag in ("HOLD", "STOP"):
                if os.path.lexists(root / flag):
                    raise RuntimeError(flag)


def forecasts(records, sizes, endpoint, persistence):
    """The reset and four-lead evaluations have different origin sets and can fail separately."""
    require(len(sizes) == 16 and sizes.keys() == records.keys(), "Wrong validation cohort")
    for sid, record in records.items():
        require(record["sid"] == sid and record["sha256"] == endpoint, "Wrong forecast endpoint")
        missing = record["validation"] is None or record["four"] is None
        require(bool(record["failure"]) == missing, "Inconsistent forecast failure")
    result = {}
    for key, horizon in (("validation", 1), ("four", 4)):
        rows = []
        lengths = []
        for sid, n in sizes.items():
            row = records[sid][key]
            if row is None:
                continue
            require(row["sid"] == sid and np.all(np.asarray(row["errors"]) >= 0), "Wrong forecast")
            rows.append(row)
            lengths.append(n)
        result[key + "_runs"] = len(rows)
        score = e5_run.collect(rows, lengths, horizon, full=True) if rows else None
        if len(rows) != len(sizes):
            score = None
        if key == "validation":
            result["validation_mse"] = score["mse"] if score else None
            result["beats_persistence"] = score["mse"] < persistence if score else None
        else:
            result["four_step_mse"] = score["mse"] if score else None
            result["future_mse_8us"] = score["lead_mse"][-1] if score else None
    return result


def screens(folder, records, reset, persistence, limits):
    warm = [r["windows"]["warm"] for r in records.values()]
    pairs = [w.get("pair") for w in warm]
    tests = list(power_tests(folder.name, pairs, limits["power_log_tolerance"]))
    require(len(tests) == 21, "Wrong warm power panel")
    resolved = [t["pass"] for t in tests if t["pass"] is not None]
    grid = [
        not w["failure"]
        and not np.any(np.asarray(w["validity"]["fraction"]) > limits["grid_fraction_limit"])
        for w in warm
    ]
    stable = sum(
        ok
        and bool(w.get("pair"))
        and not np.any(np.asarray(w["validity"]["plane_counts"]) > limits["plane_count_limit"])
        for ok, w in zip(grid, warm, strict=True)
    )
    eligible = None
    if reset is not None:
        reports = [
            {"sid": sid, "digest": exports.digest(folder / "physics" / f"{sid}.json")}
            for sid in records
        ]
        index = e5_replay.summary(folder, reports, reset, persistence, limits)
        require(stable == sum(not f for f in index["warm_failures"].values()), "Warm stability")
        eligible = index["warm_screen"]["eligible"]
    cold = [r["cold"] for r in records.values()]
    return {
        "cold_stops": sum(bool(c["failure"]) for c in cold),
        "warm_stops": sum(bool(w["failure"]) for w in warm),
        "cold_grid": sum(not c["failure"] and "grid" not in c["violations"] for c in cold),
        "warm_grid": sum(grid),
        "warm_stable": stable,
        "warm_power_pass": sum(resolved) if resolved else None,
        "warm_power_resolved": len(resolved),
        "warm_eligible": eligible,
    }


def autonomous(folder, endpoint, clocks, persistence, limits):
    panel, records, scores = {}, {}, {}
    support = {s: [] for s in STARTS}
    for sid, clock in clocks.items():
        guard(folder)
        scores[sid] = load(folder / "scores" / f"{sid}.json")
        row = records[sid] = load(folder / "physics" / f"{sid}.json")
        require(row["checkpoint_sha256"] == endpoint, "Wrong replay endpoint")
        # Window failure codes become public gap labels; never export arbitrary text.
        for w in site_errors.WINDOWS:
            require(
                row["windows"][w]["failure"] in ("", "runaway", "nonfinite", "incomplete_window"),
                "Unexpected replay failure",
            )
        with np.load(folder / "metrics" / f"{sid}.npz", allow_pickle=False) as archive:
            for k, expected in clock.items():
                np.testing.assert_array_equal(archive[k], expected)
            require(tuple(archive["metrics"]) == startup_metrics.METRICS, "Wrong metrics")
            z = {k: archive[k] for k in ("sid", "frame", "cells", "metrics")}
            z.update({k: archive[k] for k in archive if k.startswith(PROFILE_PREFIXES)})
        site_errors.add_case(panel, sid, z, row)
        cold = row["cold"]
        require(
            bool(cold["failure"]) == bool(row["windows"]["tail"]["failure"])
            and (cold["failure"] or cold["steps"] == len(z["frame"]) - 1),
            "Cold completion",
        )
        for start, w in STARTS.items():
            if not row["windows"][w]["failure"]:
                invalid = z[w + "_C_invalid"]
                require(invalid.shape == (6, 34), "Radial support")
                valid = ~invalid[:2].any(axis=0)
                support[start].append(int(valid.sum()))
    sizes = {sid: len(c["frame"]) for sid, c in clocks.items()}
    result = forecasts(scores, sizes, endpoint, persistence)
    result.update(screens(folder, records, result["validation_mse"], persistence, limits))
    for start, counts in support.items():
        result[start + "_profiles"] = counts.count(34)
        result[start + "_radii"] = sum(counts)
    return panel, result


def control_scores():
    rows = read(Path(__file__).parents[1] / "m222/available.csv")
    scores = {}
    for r in rows:
        if r["model"] not in CONTROLS:
            continue
        keys = ("validation_mse", "four_step_mse", "future_mse_8us")
        row = {k: float(r[k]) for k in keys}
        row.update(validation_runs=16, four_runs=16)
        for k in ("beats_persistence", "warm_eligible"):
            row[k] = {"True": True, "False": False}[r[k]]
        for k in ("warm_power_pass", "warm_power_resolved", "warm_stable"):
            row[k] = int(r[k]) if r[k] else None
        for start in STARTS:
            for key in ("stops", "grid", "profiles", "radii"):
                k = start + "_" + key
                row[k] = int(r[k])
        scores[r["model"]] = row
    require(scores.keys() == set(CONTROLS), "Missing control")
    return scores


def diagnostics(cases, panel, scores):
    """Separatrix metrics use only supported estimates, including for trajectory means."""
    result = scorecard.heating(cases, panel)
    for start, window in STARTS.items():
        key = start + "_"
        stops = scores.get(key + "stops")
        result[key + "complete"] = len(cases) - stops if stops is not None else None
        stats = trajectory.transport([panel[c.sid, window, 12] for c in cases])
        qi = stats.pop("qi_mae")
        result.update({key + k: v for k, v in stats.items()})
        result[key + "qi_mae_kW_m2"] = qi / 1000 if qi is not None else None
    return result


class BlankMSE(str):
    """site_errors.publish formats MSE as .6f in Markdown; CSV needs an empty field."""

    def __format__(self, spec):
        return "—" if spec else ""


def markdown(rows):
    lines = [
        "# M222 ensembles · validation",
        "",
        "[Available](available.csv) · [Matched](matched.csv) · [Site errors and counts](site-errors.md) · [Pairwise contrasts](pairs.csv)",
        "",
        "| Model | Reset MSE | +8 µs MSE | Complete C/W | Grid C/W | Profiles C/W | Γ ±20% C/W | Stable | Power | Warm gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def both(row, field):
        vals = [row.get(s + "_" + field) for s in STARTS]
        return " / ".join(map(str, vals)) if None not in vals else "—"

    def mse(value):
        return f"{value:.6f}" if value is not None else "—"

    for r in rows:
        gate = {True: "Pass", False: "Fail", None: "—"}[r.get("warm_eligible")]
        cells = [r["model"], mse(r["validation_mse"]), mse(r.get("future_mse_8us"))]
        cells.extend(both(r, k) for k in ("complete", "grid", "profiles", "flux_within20"))
        cells.extend(
            str(r[k]) if r.get(k) is not None else "—" for k in ("warm_stable", "warm_power_pass")
        )
        lines.append("| " + " | ".join([*cells, gate]) + " |")
    lines += [
        "",
        "C/W = cold / warm. Counts out of 16; power tests out of 21. Γ counts separatrix estimates within 20% of Gkeyll. CSV: flux_n counts supported runs for signed Γ, Qₑ and Qᵢ means and their Gkeyll references (SI units); Qᵢ MAE in kW/m².",
        "",
        "Cold heating: separatrix Tᵢ at 1 minus 0.1 MW, 800–998 µs. Report the mean in eV only with all four geometry pairs.",
        "",
        "— = unavailable or not applicable. Forecast MSE requires all 16 cases. Trajectory means combine diagnostics, not fields: no forecast, completion, grid or warm gate. Gaps never count as measurements.",
        "",
        "Only site errors and site counts change in matched.csv. Match all 13 per site and window; pairs.csv matches only the two named models. Change = alternative − baseline.",
    ]
    return "\n".join(lines) + "\n"


def publish(dest, cases, panels, scores):
    ids = [c.sid for c in cases]
    panels = {m: panels[m] for m in MODELS}
    terminals = {
        m: {
            "step": m_ensemble.STEP if m in CONTROLS else None,
            "valid_loss": scores[m].get("validation_mse"),
        }
        for m in MODELS
    }
    for t in terminals.values():
        if t["valid_loss"] is None:
            t["valid_loss"] = BlankMSE()
    extra = {m: scores[m] | diagnostics(cases, panels[m], scores[m]) for m in MODELS}
    full = {m: {"step": t["step"], "reset": t["valid_loss"]} for m, t in terminals.items()}
    summary, _ = site_errors.summarize(ids, panels, full)
    contrasts = [
        row
        for table, row in replays.site_contrasts(ids, panels, pairs=tuple(combinations(MODELS, 2)))
        if table == "site-pairs"
    ]
    require(len(contrasts) == 78 * 9, "Incomplete site contrasts")
    guard(dest)
    dest.mkdir(parents=True, exist_ok=False)
    available = site_errors.publish(dest, ids, panels, terminals)
    for support, rows in (
        ("available", available),
        ("matched", site_errors.final_rows(summary, "matched")),
    ):
        joined = [r | extra[r["model"]] for r in rows]
        write(dest / f"{support}.csv", joined)
        if support == "available":
            (dest / "summary.md").write_text(markdown(joined))
    write(dest / "pairs.csv", contrasts)
    site_doc = dest / "site-errors.md"
    site_doc.write_text(
        site_doc.read_text().replace(
            "Validation MSE always covers all 16.",
            "Forecast MSE requires all 16. Trajectory means have no forecast MSE. "
            "Matched means use the same simulations across all 13 estimators, separately for "
            "each site and window. [Two-estimator comparisons](pairs.csv) use their own support.",
        )
    )


def forecast_cases(model, folder, cases):
    """Use each simulation once, with full coverage required for a panel mean."""
    if model in CONTROLS:
        full = load(folder / "scores/400000.json")
        by_key = {k: full[k]["by_run"] for k in ("validation", "four")}
        require(
            all([v["sid"] for v in rows] == [c.sid for c in cases] for rows in by_key.values()),
            "Unmatched validation order",
        )
        data = [{k: rows[i] for k, rows in by_key.items()} for i in range(len(cases))]
    else:
        data = [load(folder / "scores" / f"{c.sid}.json") for c in cases]
    for case, record in zip(cases, data, strict=True):
        reset, four = record["validation"], record["four"]
        yield {
            "model": model,
            "run": case.sid,
            "reset_origins": reset["origins"] if reset else None,
            "four_origins": four["origins"] if four else None,
            "validation_mse": float(np.mean(reset["errors"])) if reset else None,
            "four_step_mse": float(np.mean(four["errors"])) if four else None,
            "future_mse_8us": float(np.mean(four["errors"][-1])) if four else None,
        }


def failures(warm, limits):
    """Report each exceeded limit once per simulation. Do not score a stopped run."""
    result = {}
    for location, key, threshold in (
        ("grid", "fraction", "grid_fraction_limit"),
        ("midplane", "plane_counts", "plane_count_limit"),
    ):
        bad = None
        if not warm["failure"]:
            values = np.asarray(warm["validity"][key])
            bounds = np.asarray(limits[threshold])
            require(
                values.shape == bounds.shape == (6,) and np.isfinite(values).all(),
                "Wrong validity checks",
            )
            bad = values > bounds
        for i, name in enumerate(replays.POSITIVE):
            result[f"warm_{location}_{name}_fail"] = int(bad[i]) if bad is not None else None
    result["warm_pair_defined"] = int(bool(warm.get("pair"))) if not warm["failure"] else None
    return result


def details(roots, cases, limits, scores, dest):
    """Keep the power tests and first/late errors separate from the final-window estimators."""
    detail = {k: [] for k in ("power", "validity", "amplitude", "completion", "forecasts")}
    for model, root in roots.items():
        guard(root, dest)
        forecasts_by_case = list(forecast_cases(model, root / model, cases))
        for metric in ("validation_mse", "four_step_mse", "future_mse_8us"):
            vals = [r[metric] for r in forecasts_by_case]
            score = scores[model][metric]
            if None in vals:
                require(score is None, "Missing validation case")
            else:
                np.testing.assert_allclose(np.mean(vals), score, rtol=1e-12, atol=0)
        detail["forecasts"].extend(forecasts_by_case)
        outcomes = []
        for case in cases:
            record = load(root / model / "physics" / f"{case.sid}.json")
            warm = record["windows"]["warm"]
            cold = record["cold"]
            require(record["sid"] == case.sid, "Wrong diagnostics case")
            require(
                all(r["failure"] in ("", "nonfinite", "runaway") for r in (cold, warm)),
                "Unknown stop code",
            )
            outcomes.append(warm.get("pair"))
            for table, row in replays.warm_rows(model, record):
                detail[table].append(row)
            detail["completion"].append(
                {
                    "model": model,
                    "run": case.sid,
                    "cold_steps": cold["steps"],
                    "cold_failure": cold["failure"],
                    "warm_steps": warm["steps"],
                    "warm_failure": warm["failure"],
                    **failures(warm, limits),
                }
            )
        checks = list(power_tests(model, outcomes, limits["power_log_tolerance"]))
        resolved = [r["pass"] for r in checks if r["pass"] is not None]
        require(
            len(checks) == 21
            and len(resolved) == scores[model]["warm_power_resolved"]
            and (sum(resolved) if resolved else None) == scores[model]["warm_power_pass"],
            "Wrong power count",
        )
        detail["power"].extend(checks)
    for name, rows in detail.items():
        write(dest / f"{name}.csv", rows)


def collect(controls, df, pair, quad, evidence, dest):
    guard(Path.cwd(), Path(__file__), controls, df, pair, quad, evidence, dest)
    require(not os.path.lexists(dest), "Expected new output directory")
    pin = load(evidence / "pin.json")
    for name in ("calibration.json", "persistence.json", "scales.json"):
        require(load(evidence / "panel" / name) == load(controls / "panel" / name), "Changed panel")
    limits = load(evidence / "panel/calibration.json")
    persistence = load(evidence / "panel/persistence.json")["validation"]["mse"]
    panels, summaries = trajectory.collect(controls, df, pair, quad)
    require(panels.keys() == summaries.keys() == set(CONTROLS + TRAJECTORIES), "Wrong roster")
    scores = control_scores()
    for model in CONTROLS:
        require(scores[model]["validation_mse"] == summaries[model]["validation_mse"], "Control MSE")
    for model in TRAJECTORIES:
        scores[model] = {
            s + "_" + k: summaries[model][s + "_" + k] for s in STARTS for k in ("profiles", "radii")
        }
    cases = exports.cohort("validation")
    clocks = {}
    for c in cases:
        with np.load(controls / "m222/metrics" / f"{c.sid}.npz", allow_pickle=False) as z:
            clocks[c.sid] = {k: z[k] for k in ("marker", "frame", "time_s", "revision")}
    for run in AUTONOMOUS:
        panels[run], scores[run] = autonomous(
            evidence / run, m_ensemble.endpoint(run, pin), clocks, persistence, limits
        )
    guard(Path.cwd(), Path(__file__), controls, df, pair, quad, evidence, dest)
    publish(dest, cases, panels, scores)
    roots = {"m222": controls, "mo-d": df, "mf-f": quad, "mf-i": quad}
    details(roots | dict.fromkeys(AUTONOMOUS, evidence), cases, limits, scores, dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "df", "pair", "quad", "evidence", "dest"):
        cli.add_argument(key, type=Path)
    collect(**vars(cli.parse_args()))
