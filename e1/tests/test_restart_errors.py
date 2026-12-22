import csv
from itertools import combinations

import numpy as np
import pytest
from results.E3.restart_errors import HERE, PANEL, N, error_rows

from forecast.data import FIELDS
from freerun.inputs import endpoints


def records(name):
    with (HERE / f"restart-{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def test_orthogonal_split_and_support():
    good = {"mse": [3] * 9, "mean": [2] * 9, "fluctuation": [1] * 9}
    assert list(error_rows("low", "d0", "d1", [0], 0, good))[-1][-3:] == (3, 2, 1)
    with pytest.raises(AssertionError):
        list(error_rows("low", "d0", "d1", [0], 0, dict(good, mean=[1] * 9)))
    with pytest.raises(ValueError):
        list(error_rows("low", "d0", "d1", [0], 0, dict(good, mean=[np.nan] * 9)))


def test_restart_controls_and_all_aligned_forecasts():
    clocks = records("clocks")
    assert len(clocks) == 8 * N
    times = {}
    for r in clocks:
        state, branch, us = r["state"], r["branch"], int(r["nominal_us"])
        assert branch in PANEL[state]
        assert times.setdefault((state, us), r["actual_us"]) == r["actual_us"]
        assert int(r["rhs"]) == 3 * int(r["steps"]) + 2 * int(r["stage2"]) + int(r["stage3"])
    assert sum(int(r["steps"]) for r in clocks if r["nominal_us"] == "32") == 79765
    errors = records("errors")
    pairs = {}
    for r in errors:
        state, us = r["state"], int(r["nominal_us"])
        assert times[state, us] == r["actual_us"]
        key = state, r["left"], r["right"], us
        pairs.setdefault(key, {})[r["field"]] = [
            float(r[k]) for k in ("mse", "mean_mse", "fluctuation_mse")
        ]
    expected = set()
    for state, branches in PANEL.items():
        for left, right in combinations(("archive", *branches), 2):
            expected.update((state, left, right, 2 * i) for i in range(N))
        for name in endpoints():
            expected.update((state, "archive", name, 2 * i) for i in range(1, N))
    assert pairs.keys() == expected and len(errors) == len(expected) * 10
    batch = np.array([[p[f] for f in (*FIELDS, "mean9")] for p in pairs.values()])
    np.testing.assert_allclose(batch[:, -1], batch[:, :-1].mean(axis=1), rtol=1e-12, atol=0)
    np.testing.assert_allclose(batch[..., 0], batch[..., 1:].sum(axis=-1), rtol=1e-12, atol=0)
    for row in records("forecast"):
        if row["trajectory"] != "archive":
            key = row["state"], "archive", row["trajectory"], int(row["lead_us"])
            original = [float(row[k]) for k in ("archive_mse", "mean_mse", "fluctuation_mse")]
            np.testing.assert_allclose(pairs[key]["mean9"], original, rtol=1e-10, atol=0)
