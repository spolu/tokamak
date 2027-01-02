"""Offline ensemble reducer: no inference, private evidence or output files."""

import csv
from contextlib import contextmanager
from importlib import import_module
from io import StringIO
from pathlib import Path

import pytest

from forecast import exports
from freerun import rules

report = import_module("results.E5.e5-ensemble.report")


def test_forecasts_equal_case_weights_and_independent_failures():
    sizes = {str(i): 500 + i for i in range(16)}
    records = {}
    for i, (sid, n) in enumerate(sizes.items()):
        records[sid] = {
            "sid": sid,
            "sha256": "pin",
            "validation": {"sid": sid, "origins": n - 32, "errors": [[i] * 9]},
            "four": {"sid": sid, "origins": n - 35, "errors": [[j] * 9 for j in range(1, 5)]},
            "failure": "",
        }
    row = report.forecasts(records, sizes, "pin", 8)
    assert row["validation_mse"] == 7.5 and row["beats_persistence"]
    assert row["four_step_mse"] == 2.5 and row["future_mse_8us"] == 4
    records["0"].update(four=None, failure="nonfinite")
    row = report.forecasts(records, sizes, "pin", 8)
    assert row["validation_mse"] == 7.5 and row["four_runs"] == 15
    assert row["four_step_mse"] is row["future_mse_8us"] is None
    records["0"]["validation"] = None
    row = report.forecasts(records, sizes, "pin", 8)
    assert (
        row["validation_runs"] == 15 and row["validation_mse"] is row["beats_persistence"] is None
    )
    with pytest.raises(ValueError, match="endpoint"):
        report.forecasts(records, sizes, "different", 8)
    records["1"]["four"]["origins"] += 1
    with pytest.raises(ValueError, match="coverage"):
        report.forecasts(records, sizes, "pin", 8)


def test_screens_no_reset_keeps_stability_and_power_but_not_eligibility():
    cuts = {site: dict.fromkeys(rules.POWER, 0.1) for site in ("edge", "sep", "sol")}
    limits = {"power_log_tolerance": cuts, "grid_fraction_limit": [0], "plane_count_limit": [0]}
    pair = {site: {s: dict.fromkeys(rules.POWER, 1) for s in "AB"} for site in cuts}
    records = {
        i: {
            "cold": {"failure": "", "violations": ["grid"] if i == 0 else []},
            "windows": {
                "warm": {
                    "failure": "",
                    "validity": {"fraction": [int(i == 0)], "plane_counts": [int(i == 1)]},
                    "pair": pair,
                }
            },
        }
        for i in range(16)
    }
    row = report.screens(Path("weights-AD"), records, None, 1, limits)
    assert row["cold_grid"] == row["warm_grid"] == 15
    assert row["warm_stable"] == 14 and row["warm_eligible"] is None
    assert row["warm_power_pass"] == row["warm_power_resolved"] == 21
    records[2]["windows"]["warm"] = {"failure": "runaway"}
    row = report.screens(Path("weights-AD"), records, None, 1, limits)
    assert row["warm_stops"] == 1 and row["warm_stable"] == 13
    assert row["warm_power_pass"] is None and row["warm_power_resolved"] == 0


def test_publish_preserves_gaps_and_pair_support(monkeypatch):
    cases = exports.cohort("validation")
    truth = [1, 1, 1, 1, 1, -1000]
    panel = {
        (c.sid, w, cell): (truth, truth, "")
        for c in cases
        for w in report.site_errors.WINDOWS
        for cell in report.site_errors.SITES
    }
    panels = {m: panel.copy() for m in report.MODELS}
    scores = report.control_scores()
    for m in report.TRAJECTORIES:
        scores[m] = {"cold_profiles": 16, "warm_profiles": 16}
    for m in report.AUTONOMOUS:
        scores[m] = scores["m222"].copy()
    scores["weights-AD"].update(validation_mse=None, warm_eligible=None)
    for c in cases:
        panels["weights-AD"][c.sid, "tail", 12] = truth, None, "runaway"
        panels["stepwise-AD"][c.sid, "warm", 12] = truth, [1, 1, 1, -1, 1, 1000], ""
    panels["trajectory-AFID"][cases[0].sid, "warm", 5] = truth, None, "mf-i:density"
    output = {}

    @contextmanager
    def capture(path, mode, **kwargs):
        assert mode == "w"
        stream = StringIO()
        yield stream
        output[path.name] = list(csv.DictReader(StringIO(stream.getvalue())))

    monkeypatch.setattr(Path, "open", capture)
    monkeypatch.setattr(Path, "write_text", lambda p, text: output.update({p.name: text}))
    monkeypatch.setattr(Path, "read_text", lambda p: output[p.name])
    monkeypatch.setattr(Path, "mkdir", lambda *a, **kw: None)
    report.publish(Path("unused"), cases, panels, scores)
    rows = {r["model"]: r for r in output["available.csv"]}
    assert len(rows) == 13 and len(output["site-errors-by-run.csv"]) == 13 * 16 * 9
    assert len(output["site-errors.csv"]) == 13 * 3 * 2
    assert rows["trajectory-AFID"]["warm_edge_runs"] == "15"
    assert all(
        not rows["trajectory-AFID"][k] for k in ("validation_mse", "warm_eligible", "warm_grid")
    )
    assert rows["weights-AD"]["cold_flux_n"] == "0"
    assert not rows["weights-AD"]["cold_qi_mae_kW_m2"]
    assert rows["stepwise-AD"]["warm_inward"] == "16"
    assert float(rows["stepwise-AD"]["warm_flux_mean"]) == -1
    assert float(rows["stepwise-AD"]["warm_qi_gkeyll"]) == -1000
    assert float(rows["stepwise-AD"]["warm_qi_mean"]) == 1000
    assert float(rows["stepwise-AD"]["warm_qi_mae_kW_m2"]) == 2
    assert all(
        r["cold_separatrix_runs"] == "0" and not r["cold_separatrix_site_error"]
        for r in output["matched.csv"]
    )
    assert all(r["warm_edge_runs"] == "15" for r in output["matched.csv"])
    assert len(output["pairs.csv"]) == 78 * 9
    subset = {
        r["alternative"]: r
        for r in output["pairs.csv"]
        if r["baseline"] == "m222" and r["window"] == "tail" and r["cell"] == "12"
    }
    assert subset["mf-f"]["runs"] == "16"
    assert subset["weights-AD"]["runs"] == "0" and not subset["weights-AD"]["change"]
    assert "trajectory-AFID | — | —" in output["summary.md"]
    assert "— (0/16)" in output["site-errors.md"]
    assert "Trajectory means have no forecast MSE" in output["site-errors.md"]


def test_case_forecasts_have_identical_meaning_for_controls_and_ensembles(monkeypatch):
    cases = exports.cohort("validation")[:2]
    reset = [{"sid": c.sid, "origins": 100, "errors": [[i] * 9]} for i, c in enumerate(cases)]
    four = [{"sid": c.sid, "origins": 97, "errors": [[i] * 9 for i in range(1, 5)]} for c in cases]
    archive = {"validation": {"by_run": reset}, "four": {"by_run": four}}
    individual = {c.sid: {"validation": reset[i], "four": four[i]} for i, c in enumerate(cases)}
    folder = Path("model")
    monkeypatch.setattr(
        report, "load", lambda path: archive if path.stem == "400000" else individual[path.stem]
    )
    base = list(report.forecast_cases("m222", folder, cases))
    observed = list(report.forecast_cases("weights-AD", folder, cases))
    assert observed == [r | {"model": "weights-AD"} for r in base]
    assert base[0]["validation_mse"] == 0
    assert base[1]["four_step_mse"] == 2.5 and base[1]["future_mse_8us"] == 4
    individual[cases[0].sid]["four"] = None
    missing = next(report.forecast_cases("stepwise-FD", folder, cases))
    assert missing["validation_mse"] == 0
    assert missing["four_step_mse"] is missing["four_origins"] is missing["future_mse_8us"] is None
    reset.reverse()
    with pytest.raises(ValueError, match="order"):
        list(report.forecast_cases("m222", folder, cases))


def test_count_exceeded_limits_only_on_complete_runs():
    limits = {"grid_fraction_limit": [0.1] * 6, "plane_count_limit": [1] * 6}
    warm = {
        "failure": "",
        "validity": {"fraction": [0.1] * 2 + [0.2] * 4, "plane_counts": [0] * 5 + [2]},
    }
    row = report.failures(warm, limits)
    assert row["warm_grid_ni_fail"] == row["warm_pair_defined"] == 0
    assert row["warm_grid_Tpar_e_fail"] == row["warm_midplane_Tperp_i_fail"] == 1
    assert sum(row.values()) == 5
    assert set(report.failures({"failure": "runaway"}, limits).values()) == {None}


@pytest.mark.parametrize("flag", ["HOLD", "STOP"])
def test_parent_stop_even_for_dangling_symlink(monkeypatch, flag):
    parent = Path.cwd() / "local"
    monkeypatch.setattr(report.os.path, "lexists", lambda path: path == parent / flag)
    with pytest.raises(RuntimeError, match=flag):
        report.guard(parent / "output")
