"""Paired scoring: weighted inventories, rejected rows and unavailable prefixes."""

import csv
from pathlib import Path

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.geometric import chart, pairs, score
from gyrofluid.limiter import run


def test_inventory():
    g = np.zeros((20, 36, 16))
    g[0] = 1 + 0.01 * np.arange(36)[:, None]
    g[1] = 1.0
    g[5] = 0.001
    f = np.zeros((9, 36, 24, 16, 8))
    f[:2, ..., 0] = 1.0
    f[4:8, ..., 0] = 2.0
    f[0, ..., 1] = 0.3
    phi = np.zeros_like(f[8])
    phi[..., 1] = 0.12
    a = score.inventory(g, f, phi)
    size = 36 * 24 * 16 * np.prod(start.STEP)
    expected = 0.01 * 0.3 / np.sqrt(12) * size
    np.testing.assert_allclose(a["ne"] - a["ni"], expected, rtol=1.0e-10)
    np.testing.assert_allclose(a["old_weight_ne"], a["ni"])
    np.testing.assert_allclose(a["kinetic"], 4 * a["ni"])
    np.testing.assert_allclose(a["field"], -0.5 * 0.3 * 0.12 * a["ni"])
    obs = {"number_e": a["ne"], "number_i": a["ni"], "kinetic": a["kinetic"], "field": a["field"]}
    score.totals(a, obs)
    with pytest.raises(AssertionError):
        score.totals(a, obs | {"number_e": a["old_weight_ne"]})
    n = chart.nodal(g)
    np.testing.assert_allclose(n[..., 0].mean(-1), g[0])


def test_pair():
    a = {"status": "stop", "duration_us": 2, "steps": 1000, "stop_step": 5}
    b = a | {"stop_step": 2}
    assert pairs.displacement(a, b)["ratio"] == pytest.approx(0.4)
    assert pairs.displacement(a, a | {"status": "complete"})["difference_ns"] == pytest.approx(1990)
    assert pairs.displacement(a, a | {"status": "rejected"})["ratio"] is None


def test_previous_self():
    here = Path(__file__).resolve().parents[2] / "results/E10/gyrofluid/limiter"
    states, stops = pairs.summaries(here)
    assert len(states) == len(run.expected()) == 120
    assert len(stops) == 104
    rows = pairs.at_clocks(here, here)
    assert len(rows) == 18
    assert all(r["old_us"] == r["new_us"] and r["old_available"] for r in rows)


def test_missing_clocks(tmp_path):
    with (tmp_path / "prefix_scores.csv").open("x") as f:
        csv.writer(f).writerow(("run", "ny", "frame", "moments", "steps", "k", "step"))
    rows = pairs.at_clocks(tmp_path, tmp_path)
    assert len(rows) == 18
    assert all(r["new_closer"] is None and not r["new_available"] for r in rows)
