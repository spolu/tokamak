"""Terminal three-site error is a validation diagnostic, never a training loss."""

import numpy as np
import pytest
from results.E5 import site_errors as sites


def test_site_score_uses_absolute_errors_and_fixed_all_case_scales():
    g = np.ones((16, 6))
    g[:8, 5] = -3
    g[8:, 5] = 1
    p = np.stack([g, g])
    p[0, :8, 5] += 2
    p[0, 8:, 5] -= 2
    p[1, 0] = np.nan
    p[1, 1, 5] = 0  # A measured zero is not a gap.
    err, ok = sites.score(g, p)
    np.testing.assert_allclose(err[0], 1 / 6)
    assert np.isnan(err[1, 0]) and not ok[1, 0]
    assert ok[1, 1] and err[1, 1] == pytest.approx(3 / 2 / 6)
    assert err[1, 2] == 0
    p[0, 1, 2] = np.nan
    with pytest.raises(ValueError, match="Partial"):
        sites.score(g, p)
    g[:, 5] = 0
    with pytest.raises(ValueError, match="scale"):
        sites.score(g, p)


def test_support_intersection_is_per_site_and_window():
    ids = list(range(16))
    full = {k: {"step": 400000, "reset": 0.1} for k in ("a", "b")}
    panels = {k: {} for k in full}
    for i in ids:
        for cell in sites.SITES:
            for w in sites.WINDOWS:
                for name, panel in panels.items():
                    truth = np.ones(6)
                    gap = name == "b" and w == "tail" and (cell == 26 or (cell == 12 and i == 0))
                    panel[i, w, cell] = (truth, None, "density") if gap else (truth, truth + i, "")
    summary, runs = sites.summarize(ids, panels, full)
    assert len(summary) == 12 and len(runs) == 288
    indexed = {(r["model"], r["window"], r["support"]): r for r in summary}
    a = indexed["a", "tail", "matched"]
    assert a["edge_runs"] == 16 and a["edge_site_error"] == 7.5
    assert a["separatrix_runs"] == 15 and a["separatrix_site_error"] == 8
    assert a["sol_runs"] == 0 and a["sol_site_error"] is None
    assert indexed["a", "tail", "available"]["separatrix_site_error"] == 7.5
    assert indexed["b", "warm", "matched"]["sol_runs"] == 16
    assert all(r["validation_mse"] == 0.1 for r in summary)
    assert sum(r["site_error"] is None for r in runs) == 17
    wide = sites.final_rows(summary, "available")
    assert len(wide) == 2
    assert {k for k in wide[0] if k.endswith("_site_error")} == {
        f"{start}_{site}_site_error"
        for start in ("warm", "cold")
        for site in ("edge", "separatrix", "sol")
    }
    assert wide[1]["cold_sol_site_error"] is None and wide[1]["warm_sol_site_error"] == 7.5
    with pytest.raises(ValueError, match="Missing final"):
        sites.final_rows([r for r in summary if r["window"] != "warm"], "available")
    with pytest.raises(ValueError, match="Duplicate final"):
        sites.final_rows(summary + summary, "available")
    panels["b"][0, "warm", 5][0][2] = 3
    with pytest.raises(ValueError, match="Different Gkeyll"):
        sites.summarize(ids, panels, full)


def test_native_cell_index_and_stopped_window():
    info = {"steps": 100, "failure": ""}
    data = {"metrics": sites.startup_metrics.METRICS}
    shape = (len(data["metrics"]), 34)
    for side in "BC":
        key = f"age_{side}_"
        data[key + "values"] = np.tile(np.arange(1.0, 35.0), (shape[0], 1))
        data[key + "se"] = np.ones(shape)
        data[key + "flags"] = np.ones((*shape, 2), dtype=bool)
        data[key + "invalid"] = np.zeros((6, 34), dtype=int)
    for cell in (5, 12, 26):
        assert sites.estimates(data, "age", info, cell) == ([cell] * 6, [cell] * 6, "")
    data["age_C_invalid"][1, 11] = 1
    with pytest.raises(ValueError, match="blocked"):
        sites.estimates(data, "age", info, 12)
    data["age_C_values"][:, 11] = data["age_C_se"][:, 11] = np.nan
    assert sites.estimates(data, "age", info, 12) == ([12] * 6, None, "density")
    info["steps"] = 55
    with pytest.raises(ValueError, match="completion"):
        sites.estimates(data, "age", info, 5)
    info["failure"] = "stopped"
    data = {k: v for k, v in data.items() if not k.startswith("age_C_")}
    assert sites.estimates(data, "age", info, 5) == ([5] * 6, None, "stopped")
