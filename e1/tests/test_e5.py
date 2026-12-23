"""E5 offline gates: approved fits, runtime accounting and Antoine's Figure 2 test."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from e0.physics import EV, MASS
from results.E5 import estimate

from forecast import e5
from forecast.data import GRID
from forecast.exports import cohort
from freerun import hole


def test_exact_e5_schedules_and_models():
    assert tuple(e5.RUNS) == ("xl-1.6m", "xl-3.2m", "xxl-1.6m")
    for key, (_, targets) in e5.RUNS.items():
        plan = e5.schedule(key)
        assert plan.batch == 4 and plan.horizon == 1 and plan.seed == 17
        assert plan.updates * plan.batch == targets
        assert plan.warmup * 50 == plan.updates and plan.initialization == "scratch"
        assert plan.updates // plan.recover_every == targets // 40_000
        assert plan.select_at[-1] == plan.updates
        assert all(i % plan.recover_every == 0 for i in plan.select_at)
        assert plan.multiplier(plan.updates - 1) == pytest.approx(0.1)
    with torch.device("meta"):
        for size, n, heads in [("xl", 28_049_704, 17), ("xxl", 95_958_088, 32)]:
            model = e5.build(size)
            assert model.variant == "faft-zero" and model.history == 4
            assert sum(p.numel() for p in model.parameters()) == n == e5.PARAMETERS[size]
            assert len(model.blocks) == 6 and model.blocks[0].time.heads == heads
            state = torch.empty(4, 4, 9, *GRID)
            pred = model(state, torch.empty(4, 11, *GRID), torch.empty(4, 3))
            assert pred.shape == (4, 9, *GRID)
    with pytest.raises(ValueError):
        e5.build("l")


def test_estimate_separates_optimizer_and_lease_hours():
    frames = estimate.TRAIN * 820
    assert frames - estimate.TRAIN == 183456
    assert estimate.FRAME_BYTES == 497664
    estimates = []
    for key, (size, _) in e5.RUNS.items():
        times = [estimate.hours(key, frames, scale) for scale in estimate.factors(size)]
        assert times == sorted(times) and all(0 < train < total for train, total in times)
        estimates.append(times[1])
    assert estimates[0][0] * 2 == estimates[1][0]
    assert sum(full for _, full in estimates) == pytest.approx(118.7, abs=0.1)


def test_hole_directional_cancellation_and_missing_support():
    g = {
        "x": np.linspace(0, 0.12, GRID[0] + 1),
        "y": np.linspace(-0.1, 0.1, GRID[1] + 1),
        "z": np.linspace(-np.pi, np.pi, GRID[2] + 1),
        "bmag": np.ones(GRID),
        "jacobgeo": np.ones(GRID),
        "b_i": np.ones((3, *GRID)),
    }
    frame = np.ones((100, 9, GRID[0], 1, 1))
    frame[:, 3] = 0
    for i, par, perp in [(5, 230, 230), (10, 200, 200), (15, 132, 254)]:
        frame[:, 5, i] = par * EV / MASS["ion"]
        frame[:, 7, i] = 2 * perp * EV / MASS["ion"]
    # Nonconstant paired differences, with zero-mean variation in each 40 µs block.
    frame[:, 5, 10, 0, 0] += np.tile([0, 1, -1, 0], 25) * EV / MASS["ion"]
    fields = np.broadcast_to(frame, (100, 9, *GRID))
    result = hole.measure(fields, g)
    assert result["hole"] == "present"
    assert result["D"] == pytest.approx(30)
    assert result["Hpar"] == pytest.approx(-68)
    assert result["Hperp"] == pytest.approx(54)
    assert result["H_blocks"] == pytest.approx([40 / 3] * 5)
    for n in (1, 4):
        baseline = hole.measure(fields[:n], g, baseline=True)
        assert baseline["H"] == pytest.approx(40 / 3) and "H_blocks" not in baseline
    assert hole.measure(fields[:99], g)["missing"] == "incomplete_window"
    assert hole.measure(fields, g, failure="runaway")["missing"] == "runaway"
    frame[:, 7, 15] = 2 * 232 * EV / MASS["ion"]
    assert hole.classify(result, hole.measure(fields, g)) == "miss"
    frame[0, 1, 10] = 0
    assert hole.measure(fields, g)["missing"] == "nonpositive_ion_density"


def test_hole_scorecard_matches_published_reference():
    path = Path(__file__).resolve().parents[2] / "results/E3/hole/recovery.csv"
    sources = {"A": "A", "B": "B", "input": "I", "faft-zero-xl-400k": "C"}
    panel = {case.sid: {} for case in cohort("validation")}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["source"] not in sources:
                continue
            signs = {row["H_sign"], row["D_sign"]}
            label = (
                "present"
                if signs == {"positive"}
                else "absent"
                if "negative" in signs
                else "inconclusive"
            )
            panel[row["run"]][sources[row["source"]]] = {
                "hole": label,
                "missing": "",
                **{k: float(row[k]) for k in hole.METRICS},
            }
    result = hole.summarize(panel)
    assert result["counts"] == {
        "hit": 1,
        "correct_absence": 1,
        "false_positive": 3,
        "inconclusive": 11,
    }
    assert result["by_run"]["00254"] == "inconclusive" and result["by_run"]["00252"] == "hit"
    assert result["H"]["C"]["median"] == pytest.approx(5.29, abs=0.005)
    assert result["H"]["I"]["median"] == pytest.approx(3.11, abs=0.005)
    assert result["H"]["A"]["median"] == pytest.approx(2.67, abs=0.005)
    assert (result["H"]["vs_input"], result["H"]["vs_variability"]) == ("worse", "above")
    panel["00254"]["C"] = {"missing": "runaway"}
    partial = hole.summarize(panel)
    assert partial["support"] == 15 and partial["counts"]["missing"] == 1 and "H" not in partial
    del panel["00254"]
    with pytest.raises(ValueError, match="roster"):
        hole.summarize(panel)
