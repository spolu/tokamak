"""Check the public short-schedule scorecards independently of private payloads."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from results.E5.physics import MODELS, profile_scores

ROOT = Path(__file__).resolve().parents[2] / "results/E5"


def load(name):
    with (ROOT / "physics" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_undefined_cell_is_not_dropped():
    sample = [
        {
            "window": "age",
            "run": "test",
            "metric": "ne",
            "cell": j,
            "A": 1,
            "B": j,
            "input": 0,
            "original": j if j != 10 else np.nan,
            "trained": 2 * j,
        }
        for j in range(1, 35)
    ]
    a, _, xl, xxl = profile_scores(sample)
    assert a["rho"] is None
    assert xl["cells"] == 33 and xl["rho"] is xl["relative_l1"] is None
    assert xxl["relative_l1"] == 1 and xxl["rho"] == pytest.approx(1)
    with pytest.raises(ValueError):
        list(profile_scores(sample[1:]))


def test_aggregate_physics_support():
    profiles = load("profiles")
    assert len(profiles) == 24480 and len(load("contrasts")) == 12240
    assert len(load("traces")) == 7200
    assert len(load("violations")) == 576
    assert len(load("profile-scores")) == 2880
    for w, expected in (("age", (16, 16)), ("tail", (15, 16)), ("warm", (16, 16))):
        flux = [
            r
            for r in profiles
            if r["window"] == w and r["cell"] == "12" and r["metric"] == "exb_turb"
        ]
        assert len({r["run"] for r in flux}) == len(flux) == 16
        assert all(float(r["B"]) > 0 for r in flux)
        for key, count in zip(("xl", "xxl"), expected, strict=True):
            reached = [r for r in flux if float(r[key]) >= float(r["B"]) / 2]
            assert len(reached) == count
            assert sum(float(r["delta"]) > 0 for r in reached) == 8
    for model in MODELS:
        cold = [r for r in load("cold-frames") if r["model"] == model and r["field"] == "ne"]
        assert sum(int(r["frames"]) for r in cold) == 12640
        (screen,) = (r for r in load("screen") if r["model"] == model)
        power = [
            r
            for r in load("power")
            if r["group"] == "all" and r["model"] == model and r["train_p90_abs_log"]
        ]
        assert len(power) == 21
        assert int(screen["power_pass"]) == sum(
            float(r["median_abs_log"]) <= float(r["train_p90_abs_log"]) for r in power
        )
        assert screen["eligible"] == "False" and not screen["score"]
        assert all(r["grid_fail"] == "1" for r in load("validity") if r["checkpoint"] == model)


def test_hole_panel_and_error_reductions():
    rows = load("holes")
    assert len(rows) == 384
    for r in rows:
        assert not r["missing"]
        h = float(r["H"])
        assert h == pytest.approx((float(r["Hpar"]) + 2 * float(r["Hperp"])) / 3, abs=1e-5)
        if r["source"] == "I":
            assert not r["H_block_1"] and not r["H_block_se"]
        else:
            assert h == pytest.approx(
                np.mean([float(r[f"H_block_{i}"]) for i in range(1, 6)]), abs=1e-6
            )
    for score in load("hole-errors"):
        sample = {
            (r["run"], r["source"]): r
            for r in rows
            if r["model"] == score["model"] and r["window"] == score["window"]
        }
        ids = sorted({sid for sid, _ in sample})
        assert int(score["support"]) == len(ids) == 16
        counts = Counter(sample[sid, "C"]["classification"] for sid in ids)
        assert all(int(score[name]) == n for name, n in counts.items())
        if score["window"] == "warm":
            assert sample["00252", "C"]["classification"] == "hit"
            assert sample["00254", "C"]["classification"] == "inconclusive"
        metric = score["metric"]
        for source in "AIC":
            err = [
                abs(float(sample[sid, source][metric]) - float(sample[sid, "B"][metric]))
                for sid in ids
            ]
            np.testing.assert_allclose(
                np.quantile(err, [0.5, 0.9]),
                [float(score[source + "_median"]), float(score[source + "_p90"])],
                atol=2e-6,
            )


def test_short_forecast_reductions():
    with (ROOT / "progress.csv").open() as f:
        reference = {
            r["run"]: r
            for r in csv.DictReader(f)
            if r["scope"] == "full" and r["targets"] == "1600000"
        }
    for model in MODELS:
        rows = [r for r in load("forecasts") if r["model"] == model]
        assert len(rows) == len({(r["run"], r["field"]) for r in rows}) == 144
        values = np.array(
            [[float(r[k]) for k in ("reset", "lead_1", "lead_2", "lead_3", "lead_4")] for r in rows]
        )
        np.testing.assert_allclose(
            [values[:, 0].mean(), values[:, 1:].mean(), values[:, -1].mean()],
            [float(reference[model][k]) for k in ("reset", "four", "lead4")],
            rtol=1e-8,
        )
