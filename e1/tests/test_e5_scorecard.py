"""Check the public scorecard without access to archives or checkpoints."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from results.E5 import scorecard
from results.E5.grid.curves import read
from scipy.stats import rankdata

ROOT = Path(scorecard.__file__).parent / "scorecard"


def test_scorecard_run_coverage_and_forecast_support():
    rows = read(ROOT / "fits.csv")
    assert len({r["model"] for r in rows}) == len(rows)
    assert {r["model"] for r in rows} >= set(scorecard.NOTES) - set(scorecard.m_overlap.RUNS)
    for r in rows:
        assert int(r["step"]) * int(r["batch"]) == int(r["targets"])
        assert int(r["batch"]) in (4, 8) and int(r["context"]) in (4, 8)
        assert float(r["best_validation_mse"]) <= float(r["validation_mse"])
        assert float(r["four_step_mse"]) == pytest.approx(
            np.mean([float(r[f"lead_{t}us_mse"]) for t in (2, 4, 6, 8)]), rel=1e-12
        )
        for start in ("cold", "warm"):
            n = int(r[start + "_separatrix_runs"])
            assert n == int(r[start + "_flux_n"])
            assert (
                int(r[start + "_flux_within20"])
                <= int(r[start + "_flux_at_least_half"])
                <= n - int(r[start + "_inward"])
            )
            assert int(r[start + "_profiles"]) <= min(
                int(r[f"{start}_{s}_runs"]) for s in ("edge", "separatrix", "sol")
            )
        if r["warm_eligible"] == "True":
            assert r["warm_stable"] == r["warm_grid"] == "16"
            assert r["warm_power_pass"] == r["warm_power_resolved"] == "21"
        if r["warm_power_resolved"] == "0":
            assert not r["warm_power_pass"]


def test_reconstruct_six_scores_and_association_from_run_table():
    rows = read(ROOT / "fits.csv")
    by_run = read(ROOT / "site-errors-by-run.csv")
    assert len(by_run) == len(rows) * 16 * 3 * 3
    for a in read(ROOT / "correlations.csv"):
        y = []
        x = []
        start, site = a["start"], a["site"]
        for r in rows:
            sub = [
                o
                for o in by_run
                if o["model"] == r["model"]
                and o["site"] == site
                and o["window"] == ("tail" if start == "cold" else "warm")
            ]
            assert len({o["run"] for o in sub}) == len(sub) == 16
            assert all(bool(o["site_error"]) != bool(o["gap"]) for o in sub)
            valid = [float(o["site_error"]) for o in sub if not o["gap"]]
            key = start + "_" + site
            assert len(valid) == int(r[key + "_runs"])
            if not valid:
                assert not r[key + "_site_error"]
                continue
            assert float(r[key + "_site_error"]) == pytest.approx(
                sum(valid) / len(valid), rel=1e-12
            )
            if a["support"] == "available" or len(valid) == 16:
                x.append(float(r["validation_mse"]))
                y.append(float(r[key + "_site_error"]))
        assert len(y) == int(a["models"])
        assert np.corrcoef(rankdata(x), rankdata(y))[0, 1] == pytest.approx(float(a["spearman"]))


def test_heating_never_averages_a_partial_shape_panel():
    cases = []
    panel = {}
    for shape in range(4):
        for mw in (0.1, 1.0):
            sid = (shape, mw)
            cases.append(SimpleNamespace(kappa=shape, delta=0, power=mw, sid=sid))
            panel[sid, "age", 12] = ([1, 1, mw * 100], [1, 1, 80 - mw * 10], "")
    row = scorecard.heating(cases, panel)
    assert row["gkeyll_heating_eV"] == 90 and row["cold_heating_eV"] == -9
    panel[(3, 1.0), "age", 12] = ([1, 1, 100], None, "density")
    row = scorecard.heating(cases, panel)
    assert row["cold_heating_pairs"] == 3 and row["cold_heating_eV"] is None
