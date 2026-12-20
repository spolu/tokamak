import numpy as np
import pytest

from forecast.exports import cohort
from freerun import diagnostics, free_runs, inputs


def test_replay_keys_include_every_selected_pair_once():
    keys = free_runs.outputs()
    assert len(set(keys)) == len(keys) == 226
    assert keys[0] == "baseline.json" and keys[-1] == "index.json"
    ids = [c.sid for c in cohort("validation")]
    assert keys[1:33] == tuple(f"{n}/{sid}.npz" for n in free_runs.PRIORITY for sid in ids)
    assert set(keys[1:-1]) == {f"{n}/{sid}.npz" for n in inputs.endpoints() for sid in ids}


def test_gkeyll_decorrelation_matches_frozen_horizon():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(101, 9, 2, 4, 2)).astype("f4")
    x[:, 1] = 3
    x[:, 2] = x[0, 2]
    result = free_runs.decorrelation(x[0], x[1:])
    ref = diagnostics.horizon(x[0], x[1:], x[1:], np.ones(9))
    assert result["rho"] == [r["gkeyll"] for r in ref["leads"]]
    assert result["crossings"] == ref["gkeyll_crossings"]
    assert result["crossings"][1]["status"] == "undefined"
    assert result["crossings"][2]["status"] == "not_reached"
    with pytest.raises(ValueError):
        free_runs.decorrelation(x[0], x[2:])


def test_reference_mismatch_not_silently_accepted():
    expected = {"x": {"flag": True, "missing": None, "flux": -1.0}}
    free_runs.check_pair({"x": {**expected["x"], "flux": -1.000000000001}}, expected)
    for k, v in [("flag", False), ("missing", 0), ("flux", 1.0), ("extra", 4)]:
        with pytest.raises((ValueError, AssertionError)):
            free_runs.check_pair({"x": {**expected["x"], k: v}}, expected)
