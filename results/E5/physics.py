"""Reduce verified E5 terminal reports without loading weights or running a model."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import xl_batch
import xl_start
from forecast import e5, exports, fit
from freerun import e5_replay, hole
from freerun import startup_metrics as sm
from xxl_norms import RUNS as NORMS

from e0 import floor, reference
from results.E3 import fidelity
from results.E3B.analyze import read, write
from results.E4b import compare

ROOT = Path(__file__).parent
MODELS = ("xl-1.6m", "xxl-1.6m")


def names(row, alternative="xxl", baseline="xl"):
    """Translate E4b's paired reducer labels to the two schedules being compared."""

    def label(s):
        return s.replace("original", baseline).replace("trained", alternative)

    return {label(k): label(v) if k == "model" else v for k, v in row.items()}


def combine(records, *, warm_shift=0):
    """Bind the matching A, B and input windows, preserving cases with undefined channels."""
    x, y = records
    for k in x:
        if k.startswith("cold_") or "_C_" in k:
            continue
        np.testing.assert_array_equal(x[k], y[k])
    for tag in ("A", "B"):
        for suffix in ("values", "se", "flags", "invalid"):
            if not warm_shift:
                np.testing.assert_array_equal(x[f"tail_{tag}_{suffix}"], x[f"warm_{tag}_{suffix}"])
            np.testing.assert_array_equal(x[f"age_{tag}_{suffix}"], x[f"{tag}_{suffix}"])
    np.testing.assert_array_equal(x["age_I_values"], x["tail_I_values"])
    np.testing.assert_array_equal(x["initial_input"], x["age_I_values"])
    out = dict(x, four_values=x["warm_I_values"])
    for data, cold, warm in zip(
        records, ("original", "trained"), ("warm_control", "tail_warm"), strict=True
    ):
        for k, v in data.items():
            if k.startswith("cold_"):
                out[cold + k[4:]] = v
        for w, prefix in (("age", cold), ("tail", "tail_" + cold), ("warm", warm)):
            for k, v in data.items():
                if k.startswith(w + "_C_"):
                    out[prefix + k[len(w) + 2 :]] = v
    return out


def holes(model, case, window, entry, out):
    panel = entry["hole"]
    label = hole.classify(panel["B"], panel["C"])
    for source in ("A", "B", "I", "C"):
        t = panel[source]
        if not t["missing"]:
            np.testing.assert_allclose(
                [t["outside"] - t["inside"], (t["Hpar"] + 2 * t["Hperp"]) / 3], t["H"], atol=1e-9
            )
        row = {
            "model": model,
            "run": case.sid,
            "kappa": case.kappa,
            "delta": case.delta,
            "power_MW": case.power,
            "window": window,
            "first_frame": entry["start"],
            "source": source,
            "classification": label,
            "missing": t["missing"],
            "hole": t.get("hole"),
        }
        for k in ("inside", "outside", *hole.METRICS):
            row[k] = t.get(k)
        for k in ("D", "H"):
            row[k + "_sign"] = t.get(k + "_sign")
            for field in ("block_se", "under_sampled", "drift_flag", "tau_frames"):
                row[k + "_" + field] = t.get(k + "_check", {}).get(field)
        for i, value in enumerate(t.get("H_blocks", [None] * 5), 1):
            row[f"H_block_{i}"] = value
        out["holes"].append(row)


def warm_table(model, rows, limits, panel, out):
    valid = exports.cohort("validation")
    for r in rows.values():
        fidelity.check_validity(r, limits)
    fidelity.validity(model, rows, out, limits)
    groups = {"all": list(rows)}
    for c in valid:
        groups.setdefault(c.group, []).append(c.sid)
    for group, ids in groups.items():
        key = {"model": model, "group": group}
        subset = [rows[i] for i in ids]
        fidelity.horizon(subset, key, out)
        ref = {i: rows[i]["reference"] for i in ids}
        baseline = floor.aggregate(ref, ids=ids)
        fidelity.comparisons({i: rows[i]["pair"] for i in ids}, key, baseline, limits, out)
    screen = panel["warm_screen"]
    power = [
        r
        for r in out["power"]
        if r["model"] == model and r["group"] == "all" and r["train_p90_abs_log"] is not None
    ]
    if len(power) != 21:
        raise ValueError("Missing power comparisons")
    out["screen"].append(
        {
            "model": model,
            "stable": sum(not r["failures"] for r in rows.values()),
            "power_pass": sum(r["within_tolerance"] == 1 for r in power),
            "power_resolved": sum(r["within_tolerance"] is not None for r in power),
            "eligible": screen["eligible"],
            "reasons": ";".join(screen["reasons"]),
            "score": screen["score"],
        }
    )


def profile_scores(rows):
    """One observation per run and diagnostic. Never drop bad radii from a profile."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["window"], r["run"], r["metric"]].append(r)
    for (window, sid, metric), samples in groups.items():
        if [r["cell"] for r in samples] != list(range(1, 35)):
            raise ValueError("Incomplete radial grid")
        b = np.array([r["B"] for r in samples])
        for source in ("A", "input", "original", "trained"):
            x = np.array([r[source] for r in samples])
            n = int(np.isfinite([x, b]).all(axis=0).sum())
            error = rho = None
            if n == 34:
                if np.any(b):
                    error = np.abs(x - b).sum() / np.abs(b).sum()
                if np.ptp(x) and np.ptp(b):
                    rho = np.corrcoef(x, b)[0, 1]
            yield {
                "run": sid,
                "window": window,
                "metric": metric,
                "model": source,
                "cells": n,
                "relative_l1": error,
                "rho": rho,
            }


def schedule(model):
    if model.startswith("e4c-"):
        import e4_kinetic

        return e4_kinetic.schedule(model)
    if model in xl_start.RUNS:
        return xl_start.schedule(model)
    if model in xl_batch.RUNS:
        return xl_batch.schedule(model)
    if model in NORMS:
        return e5.schedule("xxl-1.6m")
    if model == "xxl-1m":
        import xxl_short

        return xxl_short.schedule(model)
    return e5.schedule(model)


def verify_terminal(model, folder, selection):
    """Use the checkpoint actually replayed, even if an earlier norm checkpoint won reset."""
    plan = schedule(model)
    t = selection["terminal"]["step"]
    if t not in plan.select_at:
        raise ValueError("Invalid terminal step")
    if (
        not model.startswith("e4c-")
        and model not in NORMS
        and model not in xl_batch.RUNS
        and model not in xl_start.RUNS
    ):
        if (
            t != plan.updates
            or selection["reason"] != "budget"
            or selection["selected"] != selection["terminal"]
        ):
            raise ValueError("Changed historical selection")
    else:
        rows = [read(folder / f"scores/{s:06}.json")["curve"] for s in plan.select_at if s <= t]
        if (
            [r["step"] for r in rows] != [s for s in plan.select_at if s <= t]
            or any(r["scope"] != "full" for r in rows)
            or selection["selected"] != fit.select(rows)
            or selection["reason"] != ("budget" if t == plan.updates else "early_stop")
            or (t < plan.updates and not e5.STOP.triggered(rows))
            or any(e5.STOP.triggered(rows[:j]) for j in range(1, len(rows)))
        ):
            raise ValueError("Wrong norm selection or stopping point")
    if read(folder / f"scores/{t:06}.json")["curve"] != selection["terminal"]:
        raise ValueError("Mismatched terminal score")


def short_scores(model, folder, cases, step):
    full = read(folder / f"scores/{step:06}.json")
    for case, reset, four in zip(
        cases, full["validation"]["by_run"], full["four"]["by_run"], strict=True
    ):
        if reset["sid"] != case.sid or four["sid"] != case.sid:
            raise ValueError("Forecast roster")
        # Sparse E4-C records store total errors, not a binormal decomposition.
        details = None if model.startswith("e4c-") else reset["details"]
        for j, field in enumerate(fidelity.FIELDS):
            yield {
                "model": model,
                "run": case.sid,
                "group": case.group,
                "field": field,
                "reset": reset["errors"][0][j],
                "mean_component": details["mean_mse"][j] if details is not None else None,
                "fluctuation_component": details["fluctuation_mse"][j] if details is not None else None,
                **{f"lead_{i + 1}": v[j] for i, v in enumerate(four["errors"])},
            }


def profile_view(merged, window, shift):
    """Match the warm forecast to its own A/B pair, leaving the cold tail intact."""
    if not 0 <= shift < 5:
        raise ValueError("Unexpected warm offset")
    if window != "warm" or not shift:
        return merged
    return merged | {
        "tail_" + key[5:]: value
        for key, value in merged.items()
        if key.startswith(("warm_A_", "warm_B_"))
    }


def export(source, dest, *, alternative="xxl-1.6m", control_source=None):
    sparse = alternative in ("e4c-k", "e4c-mk")
    if sparse and control_source is None:
        baseline, tag = ("n", "k") if alternative == "e4c-k" else ("m", "mk")
        pair = ("e4c-" + baseline, alternative)
        control_source = source
    elif (alternative == "xxl-1m" or alternative in NORMS) and control_source is not None:
        pair = (MODELS[1], alternative)
        baseline, tag = "xxl", "short" if alternative == "xxl-1m" else alternative
        for name in ("calibration.json", "persistence.json", "scales.json"):
            if read(source / "panel" / name) != read(control_source / "panel" / name):
                raise ValueError("Unmatched train220 reference")
    elif alternative in xl_start.RUNS and control_source is None:
        # Within-context comparisons only: one common observed warm input per pair.
        if not xl_start.schedule(alternative).startup_mix:
            raise ValueError("Expected the reweighted XL fit as alternative")
        pair = (xl_start.RUNS[alternative][0] + "-base", alternative)
        baseline, tag = "base", "boost"
        control_source = source
    elif alternative == xl_batch.B8 and control_source is None:
        pair = (xl_batch.B4, xl_batch.B8)
        baseline, tag = "b4", "b8"
        control_source = source
    elif alternative in (MODELS[1], "xl-3.2m") and control_source is None:
        pair = (MODELS[0], alternative)
        baseline, tag = "xl", "xxl" if alternative == MODELS[1] else "long"
        control_source = source
    else:
        raise ValueError("Unsupported schedule comparison")
    folders = {pair[0]: control_source / pair[0], pair[1]: source / pair[1]}
    cases = exports.cohort("validation")
    limits = read(source / "panel/calibration.json")
    persistence = (
        read(source / "panel/origin.json")["validation"]["persistence"]
        if sparse
        else read(source / "panel/persistence.json")["validation"]["mse"]
    )
    models, indices, reports = {}, {}, {}
    out = defaultdict(list)
    for model in pair:
        folder = folders[model]
        ident = read(folder / "identity.json")
        sel = read(folder / "selection.json")
        panel = read(folder / "physics.json")
        terminal = sel["terminal"]
        verify_terminal(model, folder, sel)
        if (
            ident["settings"]["run"] != model
            or ident["split"] != exports.PIN
            or [r["sid"] for r in panel["reports"]] != [c.sid for c in cases]
        ):
            raise ValueError("Wrong endpoint or roster")
        if (
            e5_replay.summary(folder, panel["reports"], terminal["valid_loss"], persistence, limits)
            != panel
        ):
            raise ValueError("Terminal summary mismatch")
        out["forecasts"].extend(short_scores(model, folder, cases, terminal["step"]))
        models[model] = (ident, terminal)
        indices[model] = panel
        reports[model] = {}
        for w, result in panel["holes"].items():
            for metric in hole.METRICS:
                info = result.get(metric, {})
                out["hole-errors"].append(
                    dict(
                        model=model,
                        window=w,
                        metric=metric,
                        support=result["support"],
                        **{
                            label: result["counts"].get(label, 0)
                            for label in (
                                "hit",
                                "miss",
                                "false_positive",
                                "correct_absence",
                                "inconclusive",
                                "missing",
                            )
                        },
                        **{
                            side + "_" + stat: info.get(side, {}).get(stat)
                            for side in "AIC"
                            for stat in ("median", "p90")
                        },
                        vs_input=info.get("vs_input"),
                        vs_variability=info.get("vs_variability"),
                    )
                )
    for i, case in enumerate(cases):
        sid = case.sid
        arrays, cold, shift = [], {}, 0
        for model, view in zip(pair, ("original", "trained"), strict=True):
            folder = folders[model]
            ident, terminal = models[model]
            info = read(folder / "physics" / (sid + ".json"))
            with np.load(folder / "metrics" / (sid + ".npz"), allow_pickle=False) as data:
                z = dict(data)
            if (
                info["checkpoint_sha256"] != terminal["checkpoint_sha256"]
                or str(z["sid"]) != sid
                or str(z["marker"]) != ident["settings"]["validation_markers"][i]
                or tuple(z["metrics"]) != sm.METRICS
                or tuple(z["channels"]) != sm.TRACE
                or not np.array_equal(z["cells"], sm.INTERIOR)
            ):
                raise ValueError("Mismatched metrics")
            if sparse:
                shift = (len(z["frame"]) - 101) % 5
                if (
                    info["warm_tail_shift"] != shift
                    or info["windows"]["warm"]["start"] != len(z["frame"]) - 100 - shift
                    or info["windows"]["tail"]["start"] != len(z["frame"]) - 100
                    or info["windows"]["age"]["start"] != 400
                ):
                    raise ValueError("Kinetic warm origin or cold window changed")
            cold[view] = info["cold"]
            if cold[view]["failure"] or len(z["cold_grid"]) != len(z["frame"]) - 1:
                raise ValueError("Incomplete cold trajectory: review before aggregation")
            for j, field in enumerate(reference.POSITIVE):
                out["cold-frames"].append(
                    {
                        "model": model,
                        "run": sid,
                        "field": field,
                        "frames": len(z["cold_grid"]),
                        "affected": np.count_nonzero(z["cold_grid"][:, j]),
                        "invalid": z["cold_grid"][:, j].sum(),
                    }
                )
            arrays.append(z)
            for w in compare.WINDOWS:
                entry = info["windows"][w]
                holes(model, case, w, entry, out)
                if entry["steps"] != 100 or entry["failure"]:
                    raise ValueError("Incomplete window: retain and review missing support")
                counts = np.array(entry["validity"]["by_lead_and_x"])
                mid = np.array(entry["validity"]["plane_by_lead_and_radius"])
                if w != "warm":
                    start = entry["start"] - 1
                    np.testing.assert_array_equal(counts.sum(2), z["cold_grid"][start : start + 100])
                    np.testing.assert_array_equal(mid, z["cold_mid"][start : start + 100])
                for j, field in enumerate(reference.POSITIVE):
                    out["violations"].append(
                        {
                            "model": model,
                            "run": sid,
                            "window": w,
                            "field": field,
                            "frames": int(counts[:, j].any(axis=1).sum()),
                            "invalid": counts[:, j].sum(),
                            "inner12": counts[:, j, :12].sum(),
                            "outer6": counts[:, j, 30:].sum(),
                            "fraction": entry["validity"]["fraction"][j],
                            "limit": limits["grid_fraction_limit"][j],
                            "grid_fail": int(
                                entry["validity"]["fraction"][j] > limits["grid_fraction_limit"][j]
                            ),
                            "midplane": mid[:, j].sum(),
                            "plane_fail": int(mid[:, j].sum() > limits["plane_count_limit"][j]),
                        }
                    )
            warm = info["windows"]["warm"]
            reports[model][sid] = {
                "validity": warm["validity"],
                "forecast": warm["horizon"],
                "pair": warm.get("pair"),
                "reference": info["reference"],
                "failures": indices[model]["warm_failures"][sid],
            }
        merged = combine(arrays, warm_shift=shift)
        for window in compare.WINDOWS:
            view_data = profile_view(merged, window, shift)
            out["profiles"].extend(compare.profiles(case, view_data, window))
        for key, rows in zip(
            ("traces", "growth", "cold-validity"),
            compare.startup(case, merged, cold, limits),
            strict=True,
        ):
            out[key].extend(rows)
    for model in pair:
        warm_table(model, reports[model], limits, indices[model], out)
    out["profile-scores"] = list(profile_scores(out["profiles"]))
    out["contrasts"] = list(compare.contrasts(out["profiles"]))
    for k in ("profile", "contrast"):
        out[k + "-errors"] = list(compare.summarize(out[k + "s"], contrast=k == "contrast"))
    if len(out["profiles"]) != 24480 or len(out["contrasts"]) != 12240 or len(out["holes"]) != 384:
        raise ValueError("Incomplete support")
    dest.mkdir(exist_ok=True, parents=True)
    for k, rows in out.items():
        write(dest / (k + ".csv"), [names(row, tag, baseline) for row in rows])
        print(k, len(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--dest", type=Path, default=ROOT / "physics")
    export(**vars(cli.parse_args()))
