import json

import numpy as np
import pytest
from results.E5 import endpoints, physics
from results.E5.deep import endpoint


def test_deep_schedule_and_selection(tmp_path):
    plan = physics.schedule(endpoint.DEEP)
    assert (plan.updates, plan.batch) == (400000, 8)
    assert physics.XXL_TAGS[endpoint.DEEP] == "deep"
    scores = tmp_path / "scores"
    scores.mkdir()
    rows = []
    for step in plan.select_at:
        loss = 1.0 if step == 350000 else 1.005
        row = {"scope": "full", "step": step, "examples": step * 8, "valid_loss": loss}
        rows.append(row)
        (scores / f"{step:06}.json").write_text(json.dumps({"curve": row}))
    selection = {"terminal": rows[-1], "selected": rows[-2], "reason": "budget"}
    physics.verify_terminal(endpoint.DEEP, tmp_path, selection)
    for bad in ({"terminal": rows[-2]}, {"selected": rows[-1]}, {"reason": "early_stop"}):
        with pytest.raises(ValueError):
            physics.verify_terminal(endpoint.DEEP, tmp_path, {**selection, **bad})


def test_control_table_requires_same_cases_and_gkeyll(tmp_path):
    table = "separatrix"
    ref = endpoint.terminal.reference(table)
    truth = [r for r in ref if r["model"] == "Gkeyll"]
    batch = [dict(r, model=endpoint.XL) for r in truth]
    path = tmp_path / "separatrix.csv"
    endpoints.write(path, truth + batch)
    rows = endpoint.controls(tmp_path, table)
    assert len(rows) == 4 * 3 * 16
    assert {r["model"] for r in rows} == {
        "Gkeyll",
        endpoint.terminal.CONTROL,
        endpoint.C,
        endpoint.XL,
    }
    endpoints.write(path, truth + batch[:-1] + [batch[0]])
    with pytest.raises(ValueError, match="support"):
        endpoint.controls(tmp_path, table)
    endpoints.write(path, [dict(truth[0], ratio="0"), *truth[1:], *batch])
    with pytest.raises(ValueError, match="Gkeyll"):
        endpoint.controls(tmp_path, table)


def test_published_terminal_transport_and_validity():
    root = endpoint.HERE / "physics"
    cases = endpoints.load(root, "separatrix")
    rows = endpoints.load(root, "summary")
    assert len(rows) == 12 and len(cases) == 240
    for model in endpoint.LABELS:
        for window in endpoints.WINDOWS:
            sub = [r for r in cases if r["model"] == model and r["window"] == window]
            assert len({r["run"] for r in sub}) == len(sub) == 16
            ratios = np.array([float(r["ratio"]) for r in sub])
            (row,) = [r for r in rows if r["model"] == model and r["window"] == window]
            assert int(row["inward"]) == (ratios < 0).sum()
            assert int(row["half"]) == (ratios >= 0.5).sum()
            assert float(row["median_ratio"]) == pytest.approx(np.median(ratios))
            assert bool(row["flux_relative_l1"]) == (int(row["radial_support"]) == 16)
    deep = {r["window"]: r for r in rows if r["model"] == endpoint.DEEP}
    assert deep["tail"]["half"] == "15" and deep["tail"]["inward"] == "1"
    assert not deep["tail"]["H_abs_error_median"] and not deep["tail"]["flux_relative_l1"]
    assert deep["warm"]["power_pass"] == "21" and deep["warm"]["grid_pass"] == "3"
    grid = endpoints.load(root, "cold-validity")
    failures = {
        r["run"]
        for r in grid
        if r["model"] == "deep" and r["window"] == "trajectory" and r["grid_fail"] == "1"
    }
    assert len(failures) == 16
