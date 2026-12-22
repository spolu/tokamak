import copy

import numpy as np
import pytest
from results.E4 import compare

from forecast.exports import cohort


def record(value):
    per_run = {c.sid: {"mse": [value] * 9} for c in cohort("validation")}
    return {
        "curve": {
            "scope": "full",
            "step": 100000,
            "examples": 400000,
            "valid_loss": value,
            "valid_h4_loss": value,
            "valid_lead_4": value,
        },
        "validation": {"by_run": per_run, "targets": 12144, "m3": {"mse": 200.0}},
        "rollout": {"valid": {"origins": 12096, "by_run": np.full((16, 4, 9), value).tolist()}},
    }


def test_paired_common_fields_only():
    a, b = record(0.25), record(0.125)
    results = list(compare.paired(a, b))
    assert len(results) == 3 * 3 * 10
    for row in results:
        assert row["runs"] == row["lower_with_13"] == (16 if row["group"] == "all" else 8)
        assert row["reduction_pct"] == 50
    same = list(compare.paired(a, a))
    assert all(row["lower_with_13"] == 0 and row["delta"] == 0 for row in same)


def test_no_partial_or_unmatched_readout():
    a = record(0.5)
    b = copy.deepcopy(a)
    b["curve"]["step"] = 75000
    with pytest.raises(ValueError):
        list(compare.paired(a, b))
    b = copy.deepcopy(a)
    b["rollout"]["valid"]["origins"] -= 1
    with pytest.raises(ValueError):
        compare.full(b)
    b = copy.deepcopy(a)
    b["rollout"]["valid"]["by_run"] = np.zeros((16, 4, 13)).tolist()
    with pytest.raises(ValueError):
        compare.full(b)
    b = copy.deepcopy(a)
    b["validation"]["by_run"].popitem()
    with pytest.raises(ValueError):
        compare.full(b)
