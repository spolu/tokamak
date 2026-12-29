"""E4-B2 terminal comparisons. Read authenticated private evidence; no inference."""

import argparse
from pathlib import Path

import e4_b2 as exp
import numpy as np
from forecast import data, e4_fields, exports
from freerun import runner
from freerun import startup_metrics as sm

from results.E3B.analyze import SITES
from results.E5 import endpoints, physics
from results.E5.startup import endpoint, interim

from . import compare

PAIRS = {"species": compare.I, "history": compare.EI}
CONTROL = Path(__file__).parents[1] / "E5/startup"


def check_warm(record, arm):
    """Check all saved outputs, not just the nine entering the shared E5 diagnostics."""
    first = int(record["origin"])
    x, y = record["standardized"], record["standardized_m3"]
    if (
        first < 7
        or not np.array_equal(record["history"], np.arange(first - 7, first + 1))
        or tuple(record["m3_fields"]) != arm.fields
        or x.dtype != np.float32
        or y.dtype != x.dtype
        or x.shape != (100, 9, 36, 24, 16)
        or y.shape != (100, arm.count, *x.shape[2:])
        or str(record["failure"])
        or int(record["failed_lead"]) != 0
    ):
        raise ValueError("Missing or mismatched warm M3 trajectory")
    for common, extra in zip(x, y, strict=True):
        if runner.stop_reason(np.concatenate((common, extra))):
            raise ValueError("Unreported warm numerical failure")


def verify(source, fields, ledger, cases):
    report = endpoints.read(ledger)
    if report["status"] != "complete" or report["revision"] != compare.PIN or report["error"]:
        raise ValueError("Not a complete E4-B2 ledger")
    proof = report["artifacts"]

    def check(key, root=source):
        exports.verify_file(root / key, proof[key])

    for key in ("draws", "preflight", "calibration", "scales", "persistence"):
        check(f"panel/{key}.json")
    streams = endpoints.read(source / "panel/draws.json")
    for run, arm in e4_fields.ARMS.items():
        for key in ("identity", "selection", "physics", "terminal_train"):
            check(f"{run}/{key}.json")
        sel = endpoints.read(source / run / "selection.json")
        terminal = sel["terminal"]["step"]
        if sel["draws"] != streams[run][str(terminal)]:
            raise ValueError("Changed terminal draw stream")
        for step in exp.schedule(run).select_at:
            if step > terminal:
                break
            key = f"{run}/scores/{step:06}.json"
            check(key)
            row = endpoints.read(source / key)["curve"]
            if row["checkpoint_sha256"] != proof[f"{run}/recover/{step:06}.pt"]["sha256"]:
                raise ValueError("Unmatched forecast checkpoint")
        for c in cases:
            check(f"{run}/metrics/{c.sid}.npz")
            check(f"{run}/physics/{c.sid}.json")
            key = f"{run}/warm/{c.sid}.npz"
            check(key, fields)
            with np.load(fields / key, allow_pickle=False) as rec:
                check_warm(rec, arm)


def heating(source, control, cases):
    """Same G₀, eight observed warm inputs, clocks, sites and reference traces for all five."""
    traces = {}
    for c in cases:
        for run in compare.LABELS:
            root = control if run == compare.BASE else source
            with np.load(root / run / "metrics" / f"{c.sid}.npz", allow_pickle=False) as data:
                z = dict(data)
            endpoint.check_history(z, 8)
            n = len(z["frame"])
            if (
                n < 501
                or not np.array_equal(z["frame"], np.arange(n))
                or tuple(z["channels"]) != sm.TRACE
                or tuple(z["metrics"]) != sm.METRICS
                or z["truth_trace"].shape != (n, len(SITES), len(sm.TRACE))
                or z["cold_trace"].shape != (n - 1, len(SITES), len(sm.TRACE))
            ):
                raise ValueError("Incomplete trajectory: review missing support")
            if run == compare.BASE:
                ref = z
                traces[c.sid, "Gkeyll"] = z["truth_trace"][:, :, sm.TRACE.index("Ti")]
            else:
                physics.combine([ref, z])
            ti = np.full((n, len(SITES)), np.nan)
            ti[1:] = z["cold_trace"][:, :, sm.TRACE.index("Ti")]
            traces[c.sid, run] = ti
    return list(endpoint.response(cases, traces, runs=tuple(compare.LABELS)))


def terminal_forecasts(source, control, cases):
    """Same terminal step, with separate reset origins and four-step first leads."""
    by_field, by_case, paired = [], [], []
    ids = [c.sid for c in cases]
    columns = ("reset", "lead1", "lead2", "lead3", "lead4", "four")
    scores = {}
    for model in compare.LABELS:
        folder = (control if model == compare.BASE else source) / model
        selection = endpoints.read(folder / "selection.json")
        physics.verify_terminal(model, folder, selection)
        step = selection["terminal"]["step"]
        if step != exp.schedule(compare.E).updates:
            raise ValueError("Unequal terminal budget: report matched steps separately")
        record = endpoints.read(folder / f"scores/{step:06}.json")
        expected = compare.reduce_record(record, ids, True)
        reset, four = (
            np.array([row["errors"] for row in record[panel]["by_run"]])
            for panel in ("validation", "four")
        )
        values = np.concatenate((reset, four, four.mean(axis=1, keepdims=True)), axis=1)
        scores[model] = values.mean(axis=2)
        np.testing.assert_allclose(scores[model][:, [0, 5, 4]].T, expected, rtol=1e-12)
        for field, means in zip(data.FIELDS, values.mean(axis=0).T, strict=True):
            by_field.append(dict(model=model, field=field, **dict(zip(columns, means, strict=True))))
    for j, case in enumerate(cases):
        meta = {"sid": case.sid, "kappa": case.kappa, "delta": case.delta, "power_MW": case.power}
        for model, panel in scores.items():
            by_case.append(dict(**meta, model=model, **dict(zip(columns, panel[j], strict=True))))
        for base, alt in compare.PAIRS:
            if np.any(scores[base][j] <= 0):
                raise ValueError("Undefined per-run change")
            change = scores[alt][j] / scores[base][j] - 1
            paired.append(
                dict(**meta, baseline=base, alternative=alt, **dict(zip(columns, change, strict=True)))
            )
    return {"fields": by_field, "cases": by_case, "changes": paired}


def export(source, fields, receipts, ledger, control, dest):
    cases = exports.cohort("validation")
    verify(source, fields, ledger, cases)
    compare.check(source, control)
    forecasts = terminal_forecasts(source, control, cases)
    response = heating(source, control, cases)
    summary = [r for r in endpoints.load(CONTROL, "summary") if r["model"] == compare.BASE]
    if [r["window"] for r in summary] != list(endpoints.WINDOWS):
        raise ValueError("Missing nine-field reference")
    for name, alt in PAIRS.items():
        folder = dest / name
        pair = physics.M3_PAIRS[alt]
        physics.export(source, folder, alternative=alt)
        endpoints.correction(
            source, fields, receipts, ledger, folder, models=pair, table=endpoints.load
        )
        endpoints.summarize(folder, models=pair, table=endpoints.load, allow_missing=True)
        for table, filename, sites, metrics in (
            ("contrasts", "shaping", set(SITES.values()), {"exb_turb", "Ti"}),
            (
                "profiles",
                "separatrix-checks",
                {"separatrix"},
                {"ne", "ne_rel", "vr_rms", "exb_corr", "exb_turb", "Ti", "Qe", "Qi"},
            ),
        ):
            rows = [
                r
                for r in endpoints.load(folder, table)
                if r["site"] in sites and r["metric"] in metrics
            ]
            endpoints.write(folder / f"{filename}.csv", rows)
        passes = endpoint.cold_passes(endpoints.load(folder, "cold-validity"), pair, cases)
        for row in endpoints.load(folder, "summary"):
            summary.append(dict(history=8, whole_cold_grid_pass=passes[row["model"]], **row))
    if len(summary) != 15 or len({(r["model"], r["window"]) for r in summary}) != 15:
        raise ValueError("Missing terminal measurements")
    endpoints.write(dest / "summary.csv", summary)
    endpoints.write(dest / "heating.csv", response)
    for name, rows in forecasts.items():
        endpoints.write(dest / f"{name}.csv", rows)


def plot(dest):
    for name, alt in PAIRS.items():
        models = {k: compare.LABELS[k] for k in physics.M3_PAIRS[alt].values()}
        interim.plot_pair(
            endpoints.load(dest / name, "separatrix"),
            dest / name / "flux.png",
            models,
            "E4-B2  ·  " + ("Electron vs ion M3" if name == "species" else "M3 history vs supervision"),
            "C8 XL  ·  Common nine fields only. Missing values are not zero. Half-flux is not an accuracy threshold.",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", nargs=5, type=Path, metavar=("EVIDENCE", "WARM", "RECEIPTS", "LEDGER", "CONTROL")
    )
    parser.add_argument("--dest", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if args.source:
        export(*args.source, args.dest)
    plot(args.dest)
