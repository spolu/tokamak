from importlib import import_module

import numpy as np
import pytest
from results.E5.grid.curves import read

trajectory = import_module("results.E5.e5-ensemble.trajectory")
A, F, I, D = trajectory.CONTROLS
CASES = trajectory.exports.cohort("validation")
IDS = [c.sid for c in CASES]
TRUTH = [2, 3, 5, 10, 4, -2]


def panel(delta):
    pred = [2, 3, 5, 10 + delta, 4 - delta, -2 + delta]
    return {
        (sid, window, cell): (TRUTH, pred, "")
        for sid in IDS
        for window in trajectory.site_errors.WINDOWS
        for cell in trajectory.site_errors.SITES
    }


def test_signed_means_precede_absolute_errors_and_sign_counts():
    controls = {A: panel(20), D: panel(-20), I: panel(8), F: panel(4)}
    key = IDS[0], "tail", 12
    assert trajectory.average(controls, (A, D))[key] == (TRUTH, TRUTH, "")
    mean = trajectory.average(controls, trajectory.CONTROLS)
    assert mean[key] == (TRUTH, [2, 3, 5, 13, 1, 1], "")
    stats = trajectory.transport([mean[key], (TRUTH, None, "density")])
    assert stats["flux_n"] == 1 and stats["flux_within20"] == 0
    assert stats["qi_mean"] == 1 and stats["qi_sign"] == 0 and stats["qi_mae"] == 3
    assert stats["qe_sign"] == 1 and stats["qe_mean"] == 1
    assert trajectory.transport([controls[D][key]])["inward"] == 1
    missing = trajectory.transport([(TRUTH, None, "stop")])
    assert missing["flux_n"] == 0 and missing["qi_mean"] is None


def test_gaps_do_not_hide_reference_or_support_mismatch():
    controls = {A: panel(1), D: panel(-1)}
    key = IDS[0], "age", 12
    controls[A][key] = TRUTH, None, "stop"
    assert trajectory.average(controls, (A, D))[key] == (TRUTH, None, "m222:stop")
    controls[D][key] = TRUTH, None, ""
    with pytest.raises(ValueError, match="gap"):
        trajectory.average(controls, (A, D))
    controls[D][key] = [1] * 6, None, "density"
    with pytest.raises(ValueError, match="Gkeyll"):
        trajectory.average(controls, (A, D))
    del controls[D][key]
    with pytest.raises(ValueError, match="keys"):
        trajectory.average(controls, (A, D))


def masks():
    return {
        **{k: np.ones(16, bool) for k in trajectory.DIAGNOSTICS},
        "cold_radii": np.ones((16, 34), bool),
        "warm_radii": np.ones((16, 34), bool),
    }


def test_run_radius_intersections_and_complete_heating_pairs():
    a, d = masks(), masks()
    a["cold_radii"][0, :2] = False
    d["cold_radii"][1, :2] = False
    a["warm_stable"][0] = d["warm_stable"][1] = False
    d["warm_radii"][2] = False
    d["warm_complete"][2] = d["warm_grid"][2] = d["warm_stable"][2] = False
    data = panel(0)
    for cell in trajectory.site_errors.SITES:
        data[IDS[2], "warm", cell] = TRUTH, None, "mo-d:stop"
    for c in CASES:
        if c.power == 1:
            data[c.sid, "age", 12] = TRUTH, [2, 3, 13, 10, 4, -2], ""
    row = trajectory.summarize(CASES, data, [a, d])
    assert row["cold_radii"] == 540 and row["cold_profiles"] == 14 and row["cold_flux_n"] == 16
    assert row["warm_stable"] == 13 and row["warm_complete"] == row["warm_flux_n"] == 15
    assert row["cold_heating_pairs"] == 4 and row["cold_heating_eV"] == 8
    high = next(c.sid for c in CASES if c.power == 1)
    data[high, "age", 12] = TRUTH, None, "density"
    row = trajectory.summarize(CASES, data, [a, d])
    assert row["cold_heating_pairs"] == 3 and row["cold_heating_eV"] is None
    a["cold_radii"][2, 11] = False
    with pytest.raises(ValueError, match="support"):
        trajectory.summarize(CASES, data, [a, d])


def test_publish_site_and_pair_support_without_ensemble_forecast(tmp_path):
    panels = {A: panel(20), F: panel(4), I: panel(8), D: panel(-20)}
    panels[I][IDS[0], "tail", 26] = TRUTH, None, "density"
    for name, members in trajectory.ENSEMBLES.items():
        panels[name] = trajectory.average(panels, members)
    summaries = {
        name: dict.fromkeys(trajectory.DIAGNOSTICS, 16)
        | {
            "step": 400000 if name in trajectory.CONTROLS else None,
            "validation_mse": 0.1 if name in trajectory.CONTROLS else None,
        }
        for name in panels
    }
    dest = tmp_path / "scores"
    trajectory.publish(dest, IDS, panels, summaries)
    available = {r["model"]: r for r in read(dest / "available.csv")}
    assert available["trajectory-AD"]["cold_sol_site_error"] == "0.0"
    assert available["trajectory-AD"]["cold_sol_runs"] == "16"
    assert available["trajectory-AFID"]["cold_sol_runs"] == "15"
    assert all(r["cold_sol_runs"] == "15" for r in read(dest / "matched.csv"))
    for file in ("site-errors", "site-summary", "available", "matched"):
        for r in read(dest / f"{file}.csv"):
            if r["model"] in trajectory.ENSEMBLES:
                assert r["validation_mse"] == r["step"] == ""
    pairs = read(dest / "pairs.csv")
    assert len(pairs) == 21 * 9
    ad = next(
        r
        for r in pairs
        if r["baseline"] == A
        and r["alternative"] == "trajectory-AD"
        and r["window"] == "tail"
        and r["site"] == "sol"
    )
    assert ad["wins"] == ad["runs"] == "16" and float(ad["change"]) < 0
