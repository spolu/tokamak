"""Verify matched XXL progress and physics independently from the published tables."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from results.E5 import endpoints, physics
from results.E5.short.endpoint import PAIR

ROOT = Path(__file__).resolve().parents[2] / "results/E5/short"
DATA = ROOT / "physics"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_short_schedule_and_pair_names():
    assert physics.schedule(PAIR["short"]).updates == 250000
    assert physics.schedule(PAIR["xxl"]).updates == 400000
    assert physics.names(
        {"model": "trained", "trained_short": 1, "original": 0}, "short", "xxl"
    ) == {
        "model": "short",
        "short_short": 1,
        "xxl": 0,
    }


def test_full_scores_and_selected_terminal():
    rows = read(ROOT / "progress.csv")
    full = [r for r in rows if r["scope"] == "full"]
    assert [int(r["targets"]) for r in full] == list(range(200000, 1000001, 200000))
    assert min(full, key=lambda r: float(r["reset"])) == full[-1]
    assert all(not r["train"] for r in full[:-1])
    assert full[-1]["train"] and not full[-1]["train_ref"]
    for k in ("reset", "four", "lead4"):
        assert int(full[-1][k + "_wins"]) == 16
        assert float(full[-1][k]) < float(full[-1][k + "_ref"])


def test_control_summary_and_correction():
    rows = read(DATA / "summary.csv")
    assert len(rows) == 6
    archived = read(ROOT.parent / "endpoints/summary.csv")
    assert [r for r in rows if r["model"] == PAIR["xxl"]] == [
        r for r in archived if r["model"] == PAIR["xxl"]
    ]
    corrections = read(DATA / "correction.csv")
    grid = read(DATA / "violations.csv")
    radial = read(DATA / "profile-scores.csv")
    for row in rows:
        model, window = row["model"], row["window"]
        sel = [r for r in grid if (r["model"], r["window"]) == (model, window)]
        assert len(sel) == 16 * 6
        assert int(row["grid_pass"]) == 16 - len({r["run"] for r in sel if int(r["grid_fail"])})
        if window == "warm":
            c = [r for r in corrections if r["model"] == model]
            assert len(c) == 16
            assert np.mean([float(r["mse"]) for r in c]) == pytest.approx(
                float(row["correction_mse"]), abs=1e-16
            )
            assert sum(int(r["grid_pass"]) for r in c) == int(row["grid_pass"])
        part = [
            r
            for r in radial
            if r["window"] == window and PAIR.get(r["model"]) == model and r["metric"] == "exb_turb"
        ]
        assert len(part) == 16
        valid = [float(r["relative_l1"]) for r in part if r["cells"] == "34"]
        assert int(row["radial_support"]) == len(valid)
        if len(valid) == 16:
            assert float(row["flux_relative_l1"]) == pytest.approx(np.median(valid))
        else:
            assert not row["flux_relative_l1"]
        if len(valid) < 9:
            assert endpoints.median_bounds(valid) == (None, None)
            assert not row["flux_l1_lower"] and not row["flux_l1_upper"]
        else:
            assert endpoints.median_bounds(valid) == pytest.approx(
                (float(row["flux_l1_lower"]), float(row["flux_l1_upper"]))
            )


def test_matched_transport_and_hole_signs():
    rows = read(DATA / "summary.csv")
    profiles = read(DATA / "profiles.csv")
    holes = read(DATA / "holes.csv")
    scores = read(DATA / "hole-errors.csv")
    assert len(profiles) == 24480 and len(holes) == 384
    for label, name in PAIR.items():
        for window in endpoints.WINDOWS:
            (row,) = [r for r in rows if (r["model"], r["window"]) == (name, window)]
            flux = [
                r
                for r in profiles
                if r["metric"] == "exb_turb" and r["cell"] == "12" and r["window"] == window
            ]
            assert len({r["run"] for r in flux}) == len(flux) == 16
            ratios = np.array([float(r[label]) / float(r["B"]) for r in flux])
            assert int(row["half"]) == np.sum(ratios >= 0.5)
            assert int(row["inward"]) == np.sum(ratios < 0)
            assert float(row["median_ratio"]) == pytest.approx(np.median(ratios))
            sample = {
                (r["run"], r["source"]): r
                for r in holes
                if r["model"] == name and r["window"] == window
            }
            ids = {r["run"] for r in flux}
            (score,) = [
                r
                for r in scores
                if r["model"] == name and r["metric"] == "H" and r["window"] == window
            ]
            counts = Counter(sample[i, "C"]["classification"] for i in ids)
            assert all(int(score[k]) == v for k, v in counts.items())
            if int(score["support"]) == 16:
                errors = [abs(float(sample[i, "C"]["H"]) - float(sample[i, "B"]["H"])) for i in ids]
                assert float(row["H_abs_error_median"]) == pytest.approx(
                    np.median(errors), abs=1e-6
                )
