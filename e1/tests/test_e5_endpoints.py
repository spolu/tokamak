"""Verify three-way physics conclusions from public aggregates, without raw exports."""

from collections import Counter

import numpy as np
import pytest
from results.E5.endpoints import (
    DEST,
    MODELS,
    ROOT,
    WINDOWS,
    difference,
    joined,
    load,
    median_bounds,
)


def test_support_bounds_and_mismatched_control():
    assert median_bounds(range(1, 17)) == (8.5, 8.5)
    assert median_bounds(range(1, 16)) == (7.5, 8.5)
    assert median_bounds(range(1, 15)) == (6.5, 8.5)
    assert median_bounds(range(8)) == (None, None)
    with pytest.raises(ValueError):
        median_bounds([-1, 1])
    with pytest.raises(ValueError, match="Different reference"):
        difference([{"xl": 2, "xxl": 4}], [{"xl": 1, "long": 4}], "profiles")


def test_profiles_and_separatrix():
    rows = joined(DEST, "profiles")
    assert len(rows) == 3 * 16 * 15 * 34
    curves = load(DEST, "radial-summary")
    summary = load(DEST, "summary")
    assert len(curves) == 135 and len(summary) == 9
    cases = load(DEST, "separatrix")
    assert len(cases) == 192
    for row in cases:
        assert float(row["exb_turb"]) == pytest.approx(
            float(row["ne_rms"]) * float(row["vr_rms"]) * float(row["exb_corr"]), rel=4e-8
        )
    for k, m in MODELS.items():
        for w in WINDOWS:
            flux = [r for r in rows if r["window"] == w and r["metric"] == "exb_turb"]
            ids = sorted({r["run"] for r in flux})
            assert len(ids) == 16
            errors = []
            reach = reverse = 0
            for sid in ids:
                values = [r for r in flux if r["run"] == sid]
                assert [int(r["cell"]) for r in values] == list(range(1, 35))
                target = np.array([float(r["B"]) for r in values])
                pred = np.array([float(r[k] or "nan") for r in values])
                if np.isfinite(pred).all():
                    errors.append(
                        np.linalg.norm(pred - target, ord=1) / np.linalg.norm(target, ord=1)
                    )
                reach += pred[11] >= target[11] / 2
                reverse += pred[11] < 0
            (score,) = [r for r in summary if r["model"] == m and r["window"] == w]
            assert int(score["half"]) == reach and int(score["inward"]) == reverse
            assert len(errors) == int(score["radial_support"])
            lo = np.median([*errors, *([0.0] * (16 - len(errors)))])
            hi = np.median([*errors, *([np.inf] * (16 - len(errors)))])
            np.testing.assert_allclose(
                [float(score["flux_l1_lower"]), float(score["flux_l1_upper"])], [lo, hi], rtol=2e-7
            )
            if len(errors) == 16:
                assert float(score["flux_relative_l1"]) == pytest.approx(np.median(errors))
            else:
                assert score["flux_relative_l1"] == ""
    inward = {
        r["run"]
        for r in cases
        if r["window"] == "tail" and r["model"] == "xl-3.2m" and float(r["ratio"]) < 0
    }
    assert inward == {"00047", "00224", "00225", "00226", "00254"}
    assert all(
        float(r["ratio"]) > 0.5
        for r in cases
        if r["window"] == "warm" and r["model"] == "xl-3.2m" and r["run"] in inward
    )


def test_all_endpoints_power_validity_and_forecasts():
    summary = load(DEST, "summary")
    corrections = load(DEST, "correction")
    power = joined(DEST, "power")
    grid = joined(DEST, "cold-validity")
    forecasts = joined(DEST, "forecasts")
    assert len(corrections) == 48
    for key, model in MODELS.items():
        (warm,) = [r for r in summary if r["model"] == model and r["window"] == "warm"]
        cases = [r for r in corrections if r["model"] == model]
        assert len({r["run"] for r in cases}) == 16
        assert sum(int(r["grid_pass"]) for r in cases) == int(warm["grid_pass"]) == 0
        assert (
            len(
                {
                    r["run"]
                    for r in grid
                    if r["window"] == "trajectory" and r["model"] == key and r["grid_fail"] == "1"
                }
            )
            == 16
        )
        for r in cases:
            assert sum(
                float(v) for k, v in r.items() if k not in ("run", "model", "mse", "grid_pass")
            ) == pytest.approx(float(r["mse"]), abs=1e-18)
        assert np.mean([float(r["mse"]) for r in cases]) == pytest.approx(
            float(warm["correction_mse"]), abs=1e-18
        )
        tests = [
            r
            for r in power
            if r["model"] == model and r["group"] == "all" and r["train_p90_abs_log"]
        ]
        assert len(tests) == 21
        assert sum(
            float(r["median_abs_log"]) <= float(r["train_p90_abs_log"]) for r in tests
        ) == int(warm["power_pass"])
        ref = max(
            (r for r in load(ROOT, "progress") if r["run"] == model and r["scope"] == "full"),
            key=lambda r: int(r["targets"]),
        )
        fields = [r for r in forecasts if r["model"] == model]
        assert len(fields) == 16 * 9
        for col, metric in [("reset", "reset"), ("lead_4", "lead4")]:
            assert np.mean([float(r[col]) for r in fields]) == pytest.approx(
                float(ref[metric]), rel=1e-8
            )


def test_all_hole_windows():
    cases = joined(DEST, "holes")
    assert len(cases) == 3 * 16 * 3 * 4
    for r in cases:
        assert not r["missing"]
        assert float(r["H"]) == pytest.approx(
            (float(r["Hpar"]) + 2 * float(r["Hperp"])) / 3, abs=1e-5
        )
    for r in joined(DEST, "hole-errors"):
        if r["metric"] != "H":
            continue
        pairs = {
            (q["run"], q["source"]): q
            for q in cases
            if q["model"] == r["model"] and q["window"] == r["window"]
        }
        ids = {sid for sid, k in pairs}
        assert len(ids) == int(r["support"]) == 16
        count = Counter(pairs[sid, "C"]["classification"] for sid in ids)
        assert all(int(r[k]) == v for k, v in count.items())
        errors = [abs(float(pairs[sid, "C"]["H"]) - float(pairs[sid, "B"]["H"])) for sid in ids]
        np.testing.assert_allclose(
            np.quantile(errors, [0.5, 0.9]), [float(r["C_median"]), float(r["C_p90"])], atol=2e-6
        )
