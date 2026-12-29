import numpy as np
import pytest
from results.E5.shaping import comparison, dense

import shaping_grid as plan
from freerun import startup_metrics


def reports(c):
    info = {
        "sid": c.original if c.kind == "pilot" else c.sid,
        "checkpoint": comparison.CHECKPOINT,
        "controls": c.controls,
        "shape": c.shape,
        "kind": c.kind,
        "endpoint": 1000,
        "reason": "",
        "valid": 1000,
        "metrics": startup_metrics.METRICS,
    }
    for key, end in (("fixed", 1000), ("fixed_previous", 900)):
        info[key + "_end"] = end
        info[key + "_values"] = np.ones((15, 34)) * end
        info[key + "_se"] = np.ones((15, 34))
        info[key + "_flags"] = np.zeros((15, 34, 2), dtype=bool)
        info[key + "_invalid"] = np.zeros((6, 34), dtype=np.int64)
    return info


@pytest.mark.parametrize("kind", list(plan.EXPECTED))
def test_dense_age_windows_do_not_create_reference_data(kind):
    c = next(p for p in plan.grid() if p.kind == kind)
    z = reports(c)
    z["fixed_values"][:, 12] = np.nan
    z["fixed_invalid"][1, 12] = 1
    row = dense.point(c, z)
    assert row["kind"] == kind and row["run"] == c.sid
    assert row["B"][13] == [1802, 2000, [None] * 6]
    assert row["A"][13][:2] == [1602, 1800]
    assert row["A"][13][2][0] and row["B"][14][2][0]
    assert "G" not in row and "stop" not in row
    with pytest.raises(ValueError, match="identity"):
        dense.point(c, z | {"sid": "wrong"})


def test_partial_is_distinct_from_failed():
    c = plan.pending()[0]
    z = reports(c)
    z.update(reason="runaway", valid=999)
    with pytest.raises(ValueError, match="failed rollout"):
        dense.point(c, z)
    del z["fixed_values"]
    row = dense.point(c, z)
    assert row["valid"] == 999 and row["B"] == {} and len(row["A"]) == 34
    assert dense.metadata(c)["valid"] is None
    with pytest.raises(ValueError, match="truncation"):
        dense.point(c, z | {"reason": ""})


def test_mixed_coordinates_fail_closed():
    c = next(p for p in plan.pending() if p.controls[1] == 0)
    z = reports(c)
    for wrong in (
        {"shape": "s999"},
        {"kind": "pilot"},
        {"controls": (1.1, 0.075, 1.0)},
        {"endpoint": 999},
    ):
        with pytest.raises(ValueError, match="Mixed dense"):
            dense.point(c, z | wrong)
