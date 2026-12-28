"""Verify X1 decisions, mode pooling and accounting from public aggregates only."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from e10 import c8_x1_verify as check

HERE = Path(__file__).resolve().parents[1] / "results/E10/c8/x1"


def rows(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_pooled_decision():
    original = {(r["side"], r["species"], r["mode"]): r for r in rows("../x0/predictions")}
    results = rows("response")
    assert len(results) == 16
    for species in ("elc", "ion"):
        directional = []
        amplitude = []
        for side in ("nt", "pt"):
            part = {r["mode"]: r for r in results if r["side"] == side and r["species"] == species}
            pooled = part.pop("pooled")
            assert set(part) == {"3", "4", "5"}
            for k, row in part.items():
                expected = original[side, species, k]
                assert float(row["predicted_deg"]) == pytest.approx(
                    float(expected["weighted_rms_deg"]), rel=1e-8
                )
                assert float(row["repeat_deg"]) == pytest.approx(
                    float(expected["repeat_rms_deg"]), rel=1e-8
                )
                assert int(row["terms"]) == 12
            for key in ("terms", "same_sign", "weight", "loss_zero", "loss_rule", "loss_reverse"):
                assert sum(float(r[key]) for r in part.values()) == pytest.approx(
                    float(pooled[key]), rel=1e-10
                )
            weights = np.array([float(r["weight"]) for r in part.values()])
            for key in ("predicted_deg", "observed_deg", "repeat_deg"):
                modal = np.array([float(r[key]) for r in part.values()])
                assert np.sqrt(np.average(modal**2, weights=weights)) == pytest.approx(
                    float(pooled[key]), rel=1e-10
                )
            aligned = np.average(
                [float(r["projection"]) for r in part.values()],
                weights=weights * np.array([float(r["predicted_deg"]) ** 2 for r in part.values()]),
            )
            assert aligned == pytest.approx(float(pooled["projection"]), abs=1e-10)
            rule, zero, reverse = (
                float(pooled[k]) for k in ("loss_rule", "loss_zero", "loss_reverse")
            )
            detectable = float(pooled["observed_deg"]) > 5 * float(pooled["repeat_deg"])
            directional.append(bool(detectable and rule < reverse and aligned > 0))
            amplitude.append(detectable and rule < min(zero, reverse))
        assert json.loads((HERE / "summary.json").read_text())[species] == {
            "direction": all(directional),
            "amplitude": all(amplitude),
        }


def test_clock_closure():
    data = rows("audit")
    assert len(data) == 24
    for arm in {r["key"] for r in data}:
        start, recheck, end = [r for r in data if r["key"] == arm]
        assert [r["tag"] for r in (start, recheck, end)] == ["check", "origin", "target"]
        assert start["time_s"] == recheck["time_s"]
        assert 1.8e-6 < float(end["time_s"]) - float(start["time_s"]) < 2.2e-6
        assert int(start["steps"]) == int(recheck["steps"]) == 0 < int(end["steps"])
    for row in data:
        assert int(row["rhs"]) == 3 * int(row["steps"]) + 2 * int(row["stage2"]) + int(
            row["stage3"]
        )
        assert float(row["face"]) < 1e-6 < float(row["opposite"])
        assert float(row["minimum_density"]) > 0
        if row["tag"] != "target":
            assert (
                max(float(row[k]) for k in ("gradient", "other", "expected", "source_difference"))
                <= 1e-6
            )
            assert max(float(row[k]) for k in ("phi", "vx", "vy")) <= 1e-7
            assert float(row["mean_y_rms"]) < 0.01
    assert sum(int(r["steps"]) for r in data) == 6362


def test_endpoint_scaling_and_projection_sign():
    source = {(r["side"], r["species"], r["source"], r["quantity"]): r for r in rows("sources")}
    extra = rows("source-endpoints")
    assert len(source) == 24 and len(extra) == 16
    for r in extra:
        q = source[r["side"], r["species"], r["source"], r["quantity"]]
        assert float(r["endpoint_relative"]) * float(r["final_norm"]) == pytest.approx(
            float(q["final_difference"]) * float(r["initial_norm"]), rel=1e-10, abs=0
        )
    q = check.scalar([(-0.001, -0.1, 0.0001, 2), (0.0001, -0.05, 0.00001, 1)])
    assert q["direction"] == 1 and q["amplitude"] == 0
