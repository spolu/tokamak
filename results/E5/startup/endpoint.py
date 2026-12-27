"""Reduce verified XL startup endpoints. No training, inference or remote access."""

import argparse
from pathlib import Path

import numpy as np
import xl_start as xs
from forecast import e5_panel, exports
from freerun import startup_metrics as sm

from e0 import reference
from results.E3B.analyze import SITES
from results.E5 import endpoints, physics
from results.E5.startup.compare import PIN, A, B, C, D, check_pair

PAIRS = {4: {"base": A, "boost": B}, 8: {"base": C, "boost": D}}
# Frame intervals are half-open. Exclude the initial observation from every forecast score.
BANDS = ((1, 2), (1, 21), (1, 101), (100, 200), (200, 300), (300, 400), (400, 500))


def verify(source, ledger, cases, *, config=xs, revision=PIN, check_inputs=check_pair):
    report = endpoints.read(ledger)
    if (
        report["status"] != "complete"
        or report["revision"] != revision
        or report["error"] is not None
    ):
        raise ValueError("Wrong XL terminal ledger")
    proof = report["artifacts"]

    def check(key):
        exports.verify_file(source / key, proof[key])

    for name in ("calibration", "persistence", "draws", "scales", "preflight"):
        check(f"panel/{name}.json")
    streams = endpoints.read(source / "panel/draws.json")
    for run in config.RUNS:
        for name in ("identity", "selection", "terminal_train", "physics"):
            check(f"{run}/{name}.json")
        for case in cases:
            check(f"{run}/physics/{case.sid}.json")
            check(f"{run}/metrics/{case.sid}.npz")
        selection = endpoints.read(source / run / "selection.json")
        terminal = selection["terminal"]
        plan = config.schedule(run)
        step = terminal["step"]
        if step not in plan.select_at or terminal["examples"] != step * plan.batch:
            raise ValueError("Invalid terminal training clock")
        for n in plan.select_at:
            if n > step:
                break
            key = f"{run}/scores/{n:06}.json"
            check(key)
            digest = proof[f"{run}/recover/{n:06}.pt"]["sha256"]
            if endpoints.read(source / key)["curve"]["checkpoint_sha256"] != digest:
                raise ValueError("Unmatched XL recovery checkpoint")
        if selection["draws"] != streams[run][str(step)]:
            raise ValueError("Changed sampler at terminal checkpoint")
    check_inputs(source, [case.sid for case in e5_panel.training()])


def check_history(z, slots):
    """Independently recover the held means from observed, not predicted, frames."""
    if slots not in PAIRS:
        raise ValueError("Unsupported observed history")
    truth = z["truth_trace"]
    cells = np.array(list(SITES)) - 1
    for window, frames in (
        ("age", slice(0, 1)),
        ("tail", slice(0, 1)),
        ("warm", slice(-100 - slots, -100)),
    ):
        for field in ("ne", "Te", "Ti"):
            held = z[f"{window}_I_values"][sm.METRICS.index(field), cells]
            expected = truth[frames, :, sm.TRACE.index(field)].mean(0)
            np.testing.assert_allclose(held, expected, rtol=1e-8, atol=0, equal_nan=False)


def check_references(records):
    """Within a context even I must match; across contexts only warm I may differ."""
    if set(records) != set(xs.RUNS):
        raise ValueError("Missing XL context or sampler")
    for slots, pair in PAIRS.items():
        left, right = (records[k] for k in pair.values())
        check_history(left, slots)
        for z in (left, right):
            if set(z) != set(records[A]):
                raise ValueError("Different metric schemas")
            for k, value in z.items():
                if k.startswith("cold_") or "_C_" in k:
                    continue
                reference = left if k.startswith("warm_I_") else records[A]
                np.testing.assert_array_equal(value, reference[k], err_msg=k)


def response(cases, traces, *, runs=tuple(xs.RUNS)):
    """Signed 1 minus 0.1 MW Ti differences at identical nominal ages. No gap filling."""
    pairs = {}
    for case in cases:
        if case.power in (0.1, 1.0):
            pair = pairs.setdefault((case.kappa, case.delta), {})
            if case.power in pair:
                raise ValueError("Duplicate validation power")
            pair[case.power] = case.sid
    if len(pairs) != 4 or any(set(pair) != {0.1, 1.0} for pair in pairs.values()):
        raise ValueError("Missing validation power or geometry")
    for (kappa, delta), pair in sorted(pairs.items()):
        low, high = pair[0.1], pair[1.0]
        for start, stop in BANDS:
            for i, site in enumerate(SITES.values()):
                row = {
                    "kappa": kappa,
                    "delta": delta,
                    "site": site,
                    "first_frame": start,
                    "last_frame": stop - 1,
                }
                for name in ("Gkeyll", *runs):
                    values = []
                    for sid in (low, high):
                        block = traces[sid, name][start:stop, i]
                        if len(block) != stop - start:
                            raise ValueError("Incomplete trajectory")
                        values.append(block.mean() if np.isfinite(block).all() else None)
                    row[name] = None if None in values else values[1] - values[0]
                yield row


def thermal(source, cases, *, slots=None, pair=None):
    if pair is not None and (slots not in PAIRS or len(set(pair.values())) != 2 or len(pair) != 2):
        raise ValueError("Expected a single matched context pair")
    runs = tuple(xs.RUNS if slots is None else (pair or PAIRS[slots]).values())
    traces = {}
    for case in cases:
        records = {}
        for run in runs:
            with np.load(source / run / "metrics" / f"{case.sid}.npz", allow_pickle=False) as data:
                z = records[run] = dict(data)
            n = len(z["frame"])
            if (
                not np.array_equal(z["frame"], np.arange(n))
                or n < 501
                or tuple(z["channels"]) != sm.TRACE
                or tuple(z["metrics"]) != sm.METRICS
                or z["truth_trace"].shape != (n, len(SITES), len(sm.TRACE))
                or z["cold_trace"].shape != (n - 1, len(SITES), len(sm.TRACE))
            ):
                raise ValueError("Unexpected trajectory coverage")
            # Index predictions by Gkeyll frame, leaving unpredicted G0 undefined.
            ti = np.full((n, len(SITES)), np.nan)
            ti[1:] = z["cold_trace"][:, :, sm.TRACE.index("Ti")]
            traces[case.sid, run] = ti
        if slots is None:
            check_references(records)
        else:
            for z in records.values():
                check_history(z, slots)
            physics.combine(list(records.values()))
        truth = records[runs[0]]["truth_trace"]
        traces[case.sid, "Gkeyll"] = truth[:, :, sm.TRACE.index("Ti")].copy()
    return list(response(cases, traces, runs=runs))


def cold_passes(rows, pair, cases):
    """Cold validity uses pair tags, while the summary uses full fit names."""
    expected = {(c.sid, field) for c in cases for field in reference.POSITIVE}
    passes = {}
    for tag, run in pair.items():
        grid = [r for r in rows if r["model"] == tag and r["window"] == "trajectory"]
        if (
            len(grid) != len(expected)
            or {(r["run"], r["field"]) for r in grid} != expected
            or any(r["complete"] != "1" or r["grid_fail"] not in ("0", "1") for r in grid)
        ):
            raise ValueError("Missing whole-trajectory validity")
        passes[run] = len(cases) - len({r["run"] for r in grid if int(r["grid_fail"])})
    return passes


def reduce_pair(source, fields, receipts, ledger, folder, *, cases, slots, pair, alternative):
    """Reduce only pairs with a common history, Gkeyll panel and score support."""
    if len(pair) != 2 or list(pair.values())[-1] != alternative:
        raise ValueError("Wrong baseline or alternative")
    if any(physics.schedule(run).history != slots for run in pair.values()):
        raise ValueError("Incompatible history")
    summary = []
    physics.export(source, folder, alternative=alternative)
    # Keep uncertainty and drift flags beside the reported site measurements.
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
    endpoints.correction(
        source, fields, receipts, ledger, folder, models=pair, table=endpoints.load
    )
    endpoints.summarize(folder, models=pair, table=endpoints.load, allow_missing=True)
    passes = cold_passes(endpoints.load(folder, "cold-validity"), pair, cases)
    warm = endpoints.load(folder, "correction")
    for row in endpoints.load(folder, "summary"):
        run = row["model"]
        if row["window"] == "warm":
            count = sum(int(r["grid_pass"]) for r in warm if r["model"] == run)
            if count != int(row["grid_pass"]):
                raise ValueError("Warm correction and validity disagree")
        summary.append(dict(history=slots, whole_cold_grid_pass=passes[run], **row))
    return summary


def export(source, fields, receipts, ledger, dest):
    cases = exports.cohort("validation")
    verify(source, ledger, cases)
    heating = thermal(source, cases)
    summary = []
    for slots, pair in PAIRS.items():
        summary.extend(
            reduce_pair(
                source,
                fields,
                receipts,
                ledger,
                dest / f"c{slots}",
                cases=cases,
                slots=slots,
                pair=pair,
                alternative=pair["boost"],
            )
        )
    endpoints.write(dest / "summary.csv", summary)
    endpoints.write(dest / "heating.csv", heating)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source",
        nargs=4,
        type=Path,
        required=True,
        metavar=("EVIDENCE", "FIELDS", "RECEIPTS", "LEDGER"),
    )
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    export(*args.source, args.dest)
