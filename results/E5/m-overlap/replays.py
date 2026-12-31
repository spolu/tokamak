"""M overlap terminal readout, from authenticated small evidence only."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import startup_metrics

from e0.reference import POSITIVE
from results.E5 import physics, scorecard, site_errors
from results.E5.grid.curves import load, write
from results.E5.startup.endpoint import check_history

compare = import_module("results.E5.m-overlap.compare")
patch = import_module("results.E5.m-patch.rollouts")
transport = import_module("results.E5.m-patch.transport")
require = compare.require
SHARED = (*range(1, 11), *range(13, 35))


def warm_rows(model, record):
    """One warm start per case. Count nonpositive cells before and after feedback."""
    warm = record["windows"]["warm"]
    count = warm["steps"]
    base = {"model": model, "run": record["sid"], "steps": count, "failure": warm["failure"]}
    leads = warm["horizon"]["leads"] if count else []
    require(len(leads) == count and (count == 100 or warm["failure"]), "Warm coverage")
    if count:
        bad = np.asarray(warm["validity"]["by_lead_and_x"])
        require(bad.shape == (count, 6, 36), "Warm shape")
    for first, last in ((1, 1), (51, 100)):
        complete = last <= count
        values = base | {"first_step": first, "last_step": last, "complete": int(complete)}
        for i, field in enumerate(POSITIVE):
            segment = bad[first - 1 : last, i] if complete else None
            values[field + "_bad_per_frame"] = float(segment.sum() / len(segment)) if complete else None
            values[field + "_bad_outer6_per_frame"] = (
                float(segment[:, -6:].sum() / len(segment)) if complete else None
            )
        yield "validity", values
    for step in (1, 4, 32, 50, 100):
        lead = leads[step - 1] if step <= count else None
        if lead:
            require(lead["lead_us"] == 2 * step, "Warm clock")
            radial = np.asarray(lead["radial_mse"])
            require(radial.shape == (9, 36), "Warm radial shape")
            np.testing.assert_allclose(radial.mean(axis=1), lead["mse"], rtol=1e-12)
        stats = base | {"lead_us": 2 * step, "mse": float(np.mean(lead["mse"])) if lead else None}
        for i, field in ((0, "ne"), (1, "ni"), (8, "phi")):
            for k in ("retained_rms", "correlation"):
                stats[field + "_" + k] = lead[k][i] if lead else None
        yield "amplitude", stats


def disagreement(model, record, data, fields):
    """Aggregate decoder differences only where both patches reconstruct a cell."""
    require(len(fields) == 9, "Field order")
    for mode in ("cold", "warm"):
        key = f"overlap_{mode}_rms"
        require((key in data) == (model in (compare.C, compare.E)), "Codec identity")
        if key not in data:
            continue
        values = np.asarray(data[key], dtype=np.float64)
        info = record["cold"] if mode == "cold" else record["windows"]["warm"]
        good = info["steps"] - (int(bool(info["failure"])) if mode == "cold" else 0)
        require(values.shape == (good + int(bool(info["failure"])), 9, len(SHARED)), "Codec coverage")
        values = values[:good]
        require(np.isfinite(values).all() and (values >= 0).all(), "Invalid disagreement")
        windows = [("first", 0, 1)]
        if mode == "warm":
            windows.append(("warm", 0, 100))
        else:
            windows += [("age", 399, 499), ("tail", len(data["frame"]) - 101, len(data["frame"]) - 1)]
        for window, lo, hi in windows:
            sample = values[lo:hi]
            complete = len(sample) == hi - lo
            rms = np.sqrt(np.mean(sample**2, axis=0)) if complete else None
            for i, field in enumerate(fields):
                yield {
                    "model": model,
                    "run": record["sid"],
                    "start": mode,
                    "window": window,
                    "field": field,
                    "frames": len(sample),
                    "complete": int(complete),
                    **{
                        f"x{cell}": float(rms[i, j]) if complete else None
                        for j, cell in enumerate(SHARED)
                    },
                }


def export(roots, names, dest):
    require(len(set(names)) == len(names) and tuple(names[:2]) == compare.CONTROLS, "Controls")
    scores, _, _ = compare.reduce(*roots)
    sources = {run: root for root, group in zip(roots, compare.ROSTERS, strict=True) for run in group}
    full = {r["run"]: r for r in scores if r["scope"] == "full"}
    cases = exports.cohort("validation")
    clocks, references, panels, ends = {}, {}, {}, {}
    tables = {
        name: []
        for name in (
            "rollouts",
            "screens",
            "transport",
            "violations",
            "holes",
            "validity",
            "amplitude",
            "overlap",
        )
    }
    for model in names:
        src = sources[model]
        files = site_errors.fit_ledger(src, model)
        for key in ("identity.json", "selection.json", "terminal_train.json", "physics.json"):
            exports.verify_file(src / model / key, files[model + "/" + key])
        fields = load(src / model / "identity.json")["field_order"]
        require(fields[0:2] == ["elc_M0", "ion_M0"] and fields[-1] == "phi", "Order")
        ends[model] = load(src / model / "selection.json")["terminal"]
        panels[model] = site_errors.endpoint(src, model, cases, full[model], clocks, files)
        limits = load(src / "panel/calibration.json")
        panel = load(src / model / "physics.json")
        records, grid = {}, []
        for case, report in zip(cases, panel["reports"], strict=True):
            sid = case.sid
            require(report["digest"] == files[model + f"/physics/{sid}.json"]["sha256"], "Case digest")
            rec = records[sid] = load(src / model / f"physics/{sid}.json")
            with np.load(src / model / f"metrics/{sid}.npz", allow_pickle=False) as archive:
                z = dict(archive)
            require(tuple(z["metrics"]) == startup_metrics.METRICS, "Metrics")
            common = {
                k: v
                for k, v in z.items()
                if not k.startswith(("cold_", "stripe_", "overlap_")) and "_C_" not in k
            }
            check_history(common, 4)
            ref, stripes = references.setdefault(sid, (common, rec["stripe"]))
            require(ref.keys() == common.keys(), "Reference schema")
            physics.combine([ref, common])
            cold = rec["cold"]
            counts = z["cold_grid"]
            np.testing.assert_array_equal(counts[:, :2], z["stripe_cold_grid_bad"].sum(axis=2))
            require(
                len(counts) == cold["steps"] - int(bool(cold["failure"]))
                and (cold["failure"] or len(counts) == len(z["frame"]) - 1),
                "Cold coverage",
            )
            passed = len(counts) > 0 and not np.any(
                counts.mean(axis=0) / 13824 > limits["grid_fraction_limit"]
            )
            require(not len(counts) or passed == ("grid" not in cold["violations"]), "Grid screen")
            grid.append(passed and not cold["failure"])
            tables["violations"].extend(transport.violations(model, rec, z, limits))
            for table, entry in warm_rows(model, rec):
                tables[table].append(entry)
            tables["overlap"].extend(disagreement(model, rec, z, fields))
            for window in patch.WINDOWS:
                require(
                    stripes[window]["reference"] == rec["stripe"][window]["reference"],
                    "Reference contrast",
                )
                tables["rollouts"].append(patch.measure(model, case, window, rec, z)[0])
                tables["transport"].extend(transport.separatrix(model, rec, z, window, patch.SEP))
                tables["holes"].append(transport.dip(model, rec, window))
        screen = patch.screen(model, cases, records, panel, limits, grid)
        tables["screens"].append(screen | scorecard.heating(cases, panels[model]))
    dest.mkdir(parents=True, exist_ok=False)
    site_errors.publish(dest / "sites", [c.sid for c in cases], panels, ends)
    for table, rows in tables.items():
        if rows:
            write(dest / f"{table}.csv", rows)
    print({k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("controls", "ce", "df", "dest"):
        parser.add_argument(k, type=Path)
    parser.add_argument("models", choices=tuple(compare.LABELS), nargs="+")
    args = parser.parse_args()
    export((args.controls, args.ce, args.df), args.models, args.dest)
