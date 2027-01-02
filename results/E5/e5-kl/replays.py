"""Reduce authenticated K/L terminal evidence against A, F, D and the frozen FD benchmark."""

import argparse
from importlib import import_module
from itertools import combinations
from pathlib import Path

import m_ensemble
import numpy as np
from forecast import exports

from results.E5 import scorecard, site_errors
from results.E5.grid.curves import load, read, write

compare = import_module("results.E5.e5-kl.compare")
ensemble = import_module("results.E5.e5-ensemble.report")
replays = import_module("results.E5.m-overlap.replays")
stability = import_module("results.E5.m-overlap.stability")
FD = "stepwise-FD"


def benchmark(cases, sources, endpoints, evidence, dest):
    """The two-forward baseline has no training curve. Match each pair on its own support."""
    clocks, panels = {}, {}
    for run, source in sources.items():
        panels[run] = site_errors.endpoint(source, run, cases, endpoints[run], clocks)
    panel = sources[compare.A] / "panel"
    for name in ("calibration.json", "persistence.json", "scales.json"):
        compare.require(load(evidence / "panel" / name) == load(panel / name), "Different FD panel")
    pin = load(evidence / "pin.json")
    for letter, name in (("F", compare.F), ("D", compare.D)):
        selected = load(sources[name] / name / "selection.json")
        compare.require(
            selected["terminal"]["checkpoint_sha256"] == pin["members"][letter]["sha256"],
            "Wrong FD checkpoint",
        )
    clock = {}
    for case in cases:
        with np.load(
            sources[compare.A] / compare.A / "metrics" / f"{case.sid}.npz", allow_pickle=False
        ) as z:
            clock[case.sid] = {k: z[k] for k in ("marker", "frame", "time_s", "revision")}
    panels[FD], scores = ensemble.autonomous(
        evidence / FD,
        m_ensemble.endpoint(FD, pin),
        clock,
        load(panel / "persistence.json")["validation"]["mse"],
        load(panel / "calibration.json"),
    )
    published = read(Path(__file__).parents[1] / "e5-ensemble/available.csv")
    (ref,) = [row for row in published if row["model"] == FD]
    for key, value in scores.items():
        if isinstance(value, bool) or value is None:
            compare.require(ref[key] == ("" if value is None else str(value)), key)
        else:
            np.testing.assert_allclose(float(ref[key]), value, atol=0, rtol=1e-12)
    ids = [case.sid for case in cases]
    terminals = {
        run: {"step": endpoint["step"], "valid_loss": endpoint["reset"]}
        for run, endpoint in endpoints.items()
    }
    terminals[FD] = {"step": None, "valid_loss": scores["validation_mse"]}
    rows = site_errors.publish(dest, ids, panels, terminals)
    for k, value in rows[-1].items():
        if k.endswith(("_site_error", "_runs")):
            np.testing.assert_allclose(float(ref[k]), value, rtol=1e-12)

    def baseline(path):
        entries = [r for r in read(path / "site-errors-by-run.csv") if r["model"] == FD]
        index = {(r["run"], r["window"], r["cell"]): (r["site_error"], r["gap"]) for r in entries}
        compare.require(len(index) == len(entries) == 16 * 9, "Incomplete FD baseline")
        return index

    compare.require(
        baseline(dest) == baseline(Path(__file__).parents[1] / "e5-ensemble"),
        "Different stepwise F+D measurements",
    )
    pairs = [
        row
        for table, row in replays.site_contrasts(
            ids, panels, pairs=tuple((FD, name) for name in sources)
        )
        if table == "site-pairs"
    ]
    compare.require(len(pairs) == 9 * len(sources), "FD pairwise support")
    write(dest / "vs-fd.csv", pairs)
    results = []
    for row in rows:
        name = row["model"]
        if name == FD:
            folder = evidence / name
            checks = scores
        else:
            folder = sources[name] / name
            endpoint = endpoints[name]
            checks = scorecard.physics(sources[name], name, cases, panels[name])
            checks["four_step_mse"] = endpoint["four"]
            checks["future_mse_8us"] = endpoint["lead4"]
        leads = []
        for case in cases:
            warm = load(folder / "physics" / f"{case.sid}.json")["windows"]["warm"]
            if not warm["failure"]:
                last = warm["horizon"]["leads"][-1]
                values = np.asarray(last["mse"])
                compare.require(
                    last["lead_us"] == 200 and values.shape == (9,) and np.isfinite(values).all(),
                    "Wrong warm endpoint",
                )
                leads.append(float(values.mean()))
        end = float(np.mean(leads)) if len(leads) == 16 else None
        if name != FD and end is not None:
            np.testing.assert_allclose(end, checks["warm_200us_mse"], rtol=1e-12)
        stats = ensemble.diagnostics(cases, panels[name], checks)
        results.append(
            row
            | {"forwards": 2 if name == FD else 1}
            | {
                key: checks[key]
                for key in (
                    "four_step_mse",
                    "future_mse_8us",
                    "warm_eligible",
                    "warm_stable",
                    "warm_power_pass",
                    "warm_power_resolved",
                    "cold_grid",
                    "warm_grid",
                    "cold_profiles",
                    "cold_radii",
                    "warm_profiles",
                    "warm_radii",
                )
            }
            | {"warm_200us_mse": end, "warm_mse_runs": len(leads)}
            | stats
        )
    write(dest / "summary.csv", results)


def export(controls, df, pair, quad, new, evidence, dest, *, controls_only=False, series=False):
    ensemble.guard(controls, df, pair, quad, new, evidence, dest, Path.cwd(), Path(__file__))
    if controls_only:
        scores, history = compare.m222.verified(controls, df, pair, quad)
        sources = {m: history[m] for m in (compare.A, compare.F, compare.D)}
    else:
        scores, _, terminal = compare.reduce(
            controls, df, pair, quad, new, "ef67e8969d5ebb06e7d120aee1bad0cd5fe415c4"
        )
        sources = {
            compare.A: controls,
            compare.F: quad,
            compare.D: df,
            **dict.fromkeys(compare.RUNS, new),
        }
        compare.require(
            tuple(sources) == tuple(compare.LABELS) == tuple(r["run"] for r in terminal),
            "Need both verified terminal fits",
        )
    scores = [r for r in scores if r["run"] in sources]
    names = tuple(sources)
    cases = exports.cohort("validation")
    replays.export_verified(scores, sources, dest, pairs=tuple(combinations(names, 2)))
    tests = []
    for name, source in sources.items():
        limits = load(source / "panel/calibration.json")["power_log_tolerance"]
        outcomes = [
            load(source / name / "physics" / f"{c.sid}.json")["windows"]["warm"].get("pair")
            for c in cases
        ]
        tests.extend(ensemble.power_tests(name, outcomes, limits))
    compare.require(len(tests) == 21 * len(names), "Incomplete power panel")
    write(dest / "power.csv", tests)
    endpoints = {r["run"]: r for r in scores if r["scope"] == "full"}
    benchmark(cases, sources, endpoints, evidence, dest / "with-fd")
    labels = {name: (compare.LABELS[name][0][0], compare.LABELS[name][1]) for name in names}
    plots = import_module("results.E5.m-overlap.replay_plots")
    plots.overview(
        dest,
        labels=labels,
        title_prefix="M222 · K/L" if not controls_only else "Controls",
        penalty=None,
    )
    if series:
        summary, rows = stability.reduce_verified(scores, sources)
        write(dest / "stability.csv", summary)
        write(dest / "stability-series.csv", rows)
        stability.plot(rows, dest / "stability.png", models=names, labels=labels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("controls", "df", "pair", "quad", "new", "evidence", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--controls-only", action="store_true", help="Verify only A/F/D and stepwise FD")
    cli.add_argument("--series", action="store_true", help="Also require complete four-power time bins")
    export(**vars(cli.parse_args()))
