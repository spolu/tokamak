"""Reproduce the E4b headline comparisons from the public, rounded tables."""

import csv
from pathlib import Path
from statistics import median

import pytest

from forecast.exports import cohort

ROOT = Path(__file__).resolve().parents[2] / "results/E4b"


def rows(name):
    with (ROOT / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def test_paired_flux_recovery_and_common_age_rms():
    profiles = rows("profiles")
    cases = {case.sid for case in cohort("validation")}
    assert len(profiles) == 24480
    recovered = {}
    for window, counts in [("age", (0, 10)), ("tail", (0, 8)), ("warm", (15, 16))]:
        panel = [r for r in profiles if r["window"] == window and r["site"] == "separatrix"]
        flux = [r for r in panel if r["metric"] == "exb_turb"]
        assert len(flux) == len(cases) == 16 and {r["run"] for r in flux} == cases
        assert all(float(r["B"]) > 0 for r in flux)
        for model, count in zip(("original", "trained"), counts, strict=True):
            good = {r["run"] for r in flux if float(r[model]) >= 0.5 * float(r["B"])}
            assert len(good) == count
            recovered[window, model] = good
        if window == "age":
            rms = [r for r in panel if r["metric"] == "ne_rel"]
            for k, expected in (("B", 27.73), ("original", 5.77), ("trained", 27.01)):
                assert median(float(r[k]) for r in rms) * 100 == pytest.approx(expected, abs=0.005)
        if window == "tail":
            assert sum(float(r["trained"]) < 0 for r in flux) == 8
    assert recovered["tail", "trained"] < recovered["age", "trained"]


def test_complete_cold_rollouts_still_fail_whole_grid_checks():
    validity = rows("validity")
    assert len(validity) == 576
    assert all(r["complete"] == "1" and not r["failure"] for r in validity)
    for model in ("original", "trained"):
        for w in ("trajectory", "age", "tail"):
            sample = [r for r in validity if r["model"] == model and r["window"] == w]
            assert len({r["run"] for r in sample if r["grid_fail"] == "1"}) == 16
            if w == "trajectory":
                assert sum(int(r["observed"]) for r in sample if r["field"] == "ne") == 12640
            else:
                failures = {r["run"] for r in sample if r["plane_fail"] == "1"}
                assert len(failures) == (0 if model == "original" else 7 if w == "age" else 8)
