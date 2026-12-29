"""E4-C: matched, single-injection endpoints from a verified archive. No model execution."""

import argparse
from pathlib import Path

import e4_kinetic as exp
import numpy as np
from forecast import data, e5_panel, exports
from forecast.e5_inputs import require
from freerun import startup_metrics as sm

from results.E3B.analyze import SITES
from results.E4.kinetic.compare import LABELS, PAIRS, PIN, collect, read, reduce_panel
from results.E5 import endpoints, physics
from results.E5.startup.endpoint import cold_passes, response

PANELS = {"without-m3": {"n": exp.N, "k": exp.K}, "with-m3": {"m": exp.M, "mk": exp.MK}}
STEP = 80_000


def verify(source, ledger, cases):
    report = read(ledger)
    require(
        report["revision"] == PIN and report["status"] == "complete" and report["error"] is None,
        "Wrong E4-C publication",
    )
    proof = report["artifacts"]

    def check(key):
        exports.verify_file(source / key, proof[key])

    for name in ("origin", "calibration", "persistence", "draws", "scales"):
        check(f"panel/{name}.json")
    draws = read(source / "panel/draws.json")
    for run in LABELS:
        for name in ("identity", "selection", "terminal_train", "physics", "monitor/000000"):
            check(f"{run}/{name}.json")
        for case in cases:
            check(f"{run}/physics/{case.sid}.json")
            check(f"{run}/metrics/{case.sid}.npz")
        folder = source / run
        sel = read(folder / "selection.json")
        require(
            sel["terminal"]["step"] == STEP
            and sel["reason"] == "budget"
            and sel["draws"] == draws[run][str(STEP)],
            "No matched predetermined endpoint",
        )
        for step in exp.schedule(run).select_at:
            key = f"scores/{step:06}.json"
            check(f"{run}/{key}")
            check(f"{run}/monitor/{step:06}.json")
            require(
                read(folder / key)["curve"]["checkpoint_sha256"]
                == proof[f"{run}/recover/{step:06}.pt"]["sha256"],
                "Recovery link",
            )
        physics.verify_terminal(run, folder, sel)


def decision(a, b, groups, previous):
    """Ratio of run means. The magnitude cutoff applies only to the overall endpoint."""
    require(
        a.shape == b.shape == groups.shape == (16,)
        and np.isfinite([a, b]).all()
        and np.isfinite(previous)
        and (a >= 0).all()
        and (b > 0).all()
        and all(np.count_nonzero(groups == k) == 8 for k in (1.2, 1.8)),
        "Incomplete endpoint",
    )
    wins = int((a < b).sum())
    change = {}
    for kappa in (1.2, 1.8):
        mask = groups == kappa
        change[f"k{kappa}_pct"] = 100 * (a[mask].mean() / b[mask].mean() - 1)
    return {
        "previous_pct": previous,
        "change_pct": 100 * (a.mean() / b.mean() - 1),
        "wins": wins,
        **change,
        "passes": bool(
            a.mean() <= 0.95 * b.mean() and wins >= 10 and max(change.values()) < 0 and previous < 0
        ),
    }


def forecasts(source, cases, dest):
    progress, matched = collect(source, STEP)
    previous = {
        (r["arm"], r["baseline"]): r["change_pct"]
        for r in matched
        if r["metric"] == "reset" and r["targets"] == 560_000
    }
    groups = np.array([c.kappa for c in cases])
    scores, terminal, tests, effects, subsamples = {}, [], [], [], []
    shared = None
    for run, label in LABELS.items():
        folder = source / run
        train = read(folder / "terminal_train.json")
        rows = train["by_run"]
        errors = np.array([r["errors"] for r in rows])
        support = [(r["target_sha256"], r["origins"]) for r in rows]
        if shared is None:
            shared = support
        require(
            shared == support
            and [r["sid"] for r in rows] == [c.sid for c in e5_panel.training()]
            and sum(r["origins"] for r in rows) == train["origins"] == 34_697
            and errors.shape == (220, 1, 9)
            and np.isfinite(errors).all()
            and np.isclose(train["mse"], errors.mean(), rtol=1e-12, atol=0)
            and tuple(read(folder / "identity.json")["field_order"]) == data.FIELDS,
            "Training support or field order",
        )
        sel = read(folder / "selection.json")
        (last,) = [r for r in progress if r["arm"] == label and r["targets"] == 640_000]
        scores[label], _ = reduce_panel(read(folder / f"scores/{STEP:06}.json"), cases)
        terminal.append(
            {
                "arm": label,
                "best_step": sel["selected"]["step"],
                "best_reset": sel["selected"]["valid_loss"],
                "terminal_step": sel["terminal"]["step"],
                "train_reset_full": train["mse"],
                **{k: last[k] for k in ("reset", "four", "lead4", "optimizer_gpu_h")},
                "peak_gib_per_rank": sel["peak_bytes"] / 2**30,
            }
        )
    for alt, base in PAIRS:
        a, b = scores[alt], scores[base]
        key = {"arm": alt, "baseline": base}
        verdict = decision(a[:, 0].mean(1), b[:, 0].mean(1), groups, previous[alt, base])
        tests.append(key | verdict)
        for axis, values in (
            ("delta_sign", np.sign([c.delta for c in cases])),
            ("power_MW", np.array([c.power for c in cases])),
            ("kappa", groups),
        ):
            for level in np.unique(values):
                mask = values == level
                x, y = a[mask, 0].mean(1), b[mask, 0].mean(1)
                subsamples.append(
                    key
                    | {
                        "group": axis,
                        "level": level,
                        "runs": len(x),
                        "change_pct": 100 * (x.mean() / y.mean() - 1),
                        "wins": int((x < y).sum()),
                    }
                )
        for j, field in enumerate(data.FIELDS):
            x, y = a[:, 0, j], b[:, 0, j]
            effects.append(
                key
                | {
                    "field": field,
                    "change_pct": 100 * (x.mean() / y.mean() - 1),
                    "wins": int((x < y).sum()),
                    "contribution_to_delta_mse": (x - y).mean() / 9,
                }
            )
    endpoints.write(dest / "terminal.csv", terminal)
    endpoints.write(dest / "screening.csv", tests)
    endpoints.write(dest / "fields.csv", effects)
    endpoints.write(dest / "groups.csv", subsamples)
    by_case = []
    for i, case in enumerate(cases):
        for j, panel in enumerate(("reset", "lead1", "lead2", "lead3", "lead4")):
            values = {label: x[i, j].mean() for label, x in scores.items()}
            by_case.append(
                {
                    "run": case.sid,
                    "kappa": case.kappa,
                    "delta": case.delta,
                    "power_MW": case.power,
                    "panel": panel,
                    **values,
                    "interaction": (values["MK"] - values["M"]) - (values["K"] - values["N"]),
                }
            )
    endpoints.write(dest / "cases.csv", by_case)
    return by_case


def check_references(z):
    """Locate all A/B and held-input means independently on the untrimmed truth trace."""
    n = len(z["frame"])
    require(n >= 501 and np.array_equal(z["frame"], np.arange(n)), "Broken clock")
    first = (n - 101) // 5 * 5 + 1
    idx = np.array(list(SITES)) - 1
    for window, start in (("age", 400), ("tail", n - 100), ("warm", first)):
        held = slice(start - 8, start) if window == "warm" else slice(0, 1)
        spans = {"I": held, "A": slice(start - 100, start), "B": slice(start, start + 100)}
        for source, span in spans.items():
            for field in ("ne", "Te", "Ti"):
                observed = z[f"{window}_{source}_values"][sm.METRICS.index(field), idx]
                expected = z["truth_trace"][span, :, sm.TRACE.index(field)].mean(0)
                np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=0, equal_nan=False)
    return first - 1


def thermal(source, cases, dest):
    traces, clocks = {}, []
    for case in cases:
        ref = None
        for run in LABELS:
            with np.load(source / run / f"metrics/{case.sid}.npz", allow_pickle=False) as data_file:
                z = dict(data_file)
            n = len(z["frame"])
            require(
                z["truth_trace"].shape == (n, 3, len(sm.TRACE))
                and z["cold_trace"].shape == (n - 1, 3, len(sm.TRACE)),
                "Incomplete thermal support",
            )
            if ref is None:
                ref = z
                t = check_references(z)
                clocks.append(
                    {
                        "run": case.sid,
                        "cold_steps": n - 1,
                        "warm_origin": t,
                        "shift_frames": n - 101 - t,
                        "revision_changes": int(
                            np.count_nonzero(z["revision"][1:] != z["revision"][:-1])
                        ),
                    }
                )
                traces[case.sid, "Gkeyll"] = z["truth_trace"][:, :, sm.TRACE.index("Ti")]
            else:
                require(z.keys() == ref.keys(), "Mismatched metrics")
                for key in ref:
                    if not key.startswith("cold_") and "_C_" not in key:
                        np.testing.assert_array_equal(z[key], ref[key], err_msg=key)
            ti = np.full((n, 3), np.nan)
            ti[1:] = z["cold_trace"][:, :, sm.TRACE.index("Ti")]
            traces[case.sid, run] = ti
    endpoints.write(dest / "clocks.csv", clocks)
    endpoints.write(dest / "heating.csv", list(response(cases, traces, runs=tuple(LABELS))))


def export(source, fields, receipts, ledger, dest):
    cases = exports.cohort("validation")
    verify(source, ledger, cases)
    dest.mkdir(exist_ok=False)
    rows = forecasts(source, cases, dest)
    thermal(source, cases, dest)
    summary, flux = [], []
    for name, pair in PANELS.items():
        folder = dest / name
        physics.export(source, folder, alternative=list(pair.values())[-1])
        for table, filename, sites, metrics in (
            ("contrasts", "shaping", set(SITES.values()), {"exb_turb", "Ti"}),
            (
                "profiles",
                "separatrix-checks",
                {"separatrix"},
                {"ne", "ne_rel", "vr_rms", "exb_corr", "exb_turb", "Ti", "Qe", "Qi"},
            ),
        ):
            selected = [
                r
                for r in endpoints.load(folder, table)
                if r["site"] in sites and r["metric"] in metrics
            ]
            endpoints.write(folder / f"{filename}.csv", selected)
        endpoints.correction(
            source, fields, receipts, ledger, folder, models=pair, table=endpoints.load, stride=5
        )
        endpoints.summarize(folder, models=pair, table=endpoints.load, allow_missing=True)
        passes = cold_passes(endpoints.load(folder, "cold-validity"), pair, cases)
        warm = endpoints.load(folder, "correction")
        for row in endpoints.load(folder, "summary"):
            run = row["model"]
            if row["window"] == "warm":
                count = sum(int(r["grid_pass"]) for r in warm if r["model"] == run)
                require(count == int(row["grid_pass"]), "Warm correction and validity disagree")
            summary.append(dict(whole_cold_grid_pass=passes[run], **row))
        flux.extend(r for r in endpoints.load(folder, "separatrix") if r["model"] in pair.values())
    endpoints.write(dest / "summary.csv", summary)
    from results.E4.kinetic.plots import plot

    plot(dest, rows, flux, cases)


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
