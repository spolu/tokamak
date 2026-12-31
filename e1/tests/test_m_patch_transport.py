"""M patch reporting: preserve signed estimates, unsupported windows and physical counts."""

from importlib import import_module

import numpy as np
import pytest

from freerun import startup_metrics

report = import_module("results.E5.m-patch.transport")


def site_input():
    metrics = list(startup_metrics.METRICS)
    data = {"metrics": metrics}
    for key in ("tail_B_", "tail_C_"):
        data[key + "values"] = np.ones((len(metrics), 34))
        data[key + "se"] = np.zeros((len(metrics), 34))
        data[key + "flags"] = np.zeros((len(metrics), 34, 2), dtype=bool)
        data[key + "invalid"] = np.zeros((6, 34), dtype=int)
    return {"sid": "a", "windows": {"tail": {"failure": "", "start": 500}}}, data


def test_signed_flux_correlation_identity_and_flags():
    record, data = site_input()
    for metric, value in (("Qi", -50), ("ne", 4), ("exb_corr", -0.5), ("exb_turb", -2)):
        i = data["metrics"].index(metric)
        data["tail_C_values"][i, 11] = value
        data["tail_C_flags"][i, 11, 1] = True
    rows = {r["metric"]: r for r in report.separatrix("m111", record, data, "tail", 12)}
    assert rows["Qi"]["C"] == -50 and rows["Qi"]["C_drift"] == 1
    assert rows["exb_turb"]["C"] == -2 and rows["exb_turb"]["B"] == 1
    data["tail_C_values"][data["metrics"].index("exb_corr"), 11] = 0.5
    with pytest.raises(AssertionError):
        report.separatrix("m111", record, data, "tail", 12)


def test_unsupported_and_stopped_windows_do_not_erase_reference():
    record, data = site_input()
    data["tail_C_invalid"][1, 11] = 1
    with pytest.raises(ValueError, match="blocked"):
        report.separatrix("m111", record, data, "tail", 12)
    data["tail_C_values"][:, 11] = data["tail_C_se"][:, 11] = np.nan
    for failure in ("", "stopped"):
        record["windows"]["tail"]["failure"] = failure
        if failure:
            data = {k: v for k, v in data.items() if not k.startswith("tail_C_")}
        rows = report.separatrix("m111", record, data, "tail", 12)
        assert len(rows) == len(report.METRICS)
        for r in rows:
            assert r["B"] == 1 and r["C"] is None and r["C_gap"] == (failure or "density")
            assert r["C_drift"] is r["C_short"] is None


def test_validity_uses_full_grid_and_does_not_pass_stopped_trajectories():
    counts = np.zeros((100, 6, 36), dtype=int)
    counts[0, 0, 35] = 384
    counts[1, 2, 0] = 1
    fraction = counts.sum(axis=(0, 2)) / (13824 * 100)
    threshold = fraction.copy()
    threshold[2] = 0
    valid = {"by_lead_and_x": counts, "fraction": fraction}
    final = {"start": 2, "steps": 100, "failure": "", "validity": valid}
    record = {"sid": "a", "cold": {"failure": ""}, "windows": {"warm": final, "tail": final}}
    data = {
        "cold_grid": np.vstack([np.zeros((1, 6), int), counts.sum(axis=2)]),
        "stripe_warm_grid_bad": counts[:, :2].copy(),
        "frame": np.arange(102),
    }

    def rows():
        limits = {"grid_fraction_limit": threshold}
        return {
            (r["window"], r["field"]): r for r in report.violations("m111", record, data, limits)
        }

    r = rows()
    assert r["cold", "ne"]["frames"] == 101 and r["cold", "ne"]["violations"] == 384
    assert r["tail", "ne"]["exceeds"] == 0 and r["warm", "Tpar_e"]["exceeds"] == 1
    record["cold"]["failure"] = "failure"
    record["windows"]["warm"] = {"failure": "failure", "validity": None, "steps": 0}
    r = rows()
    assert r["cold", "ne"]["exceeds"] is None and r["warm", "ne"]["fraction"] is None
    assert r["tail", "ne"]["exceeds"] == 0
    data["cold_grid"][1, 0] -= 1
    with pytest.raises(AssertionError):
        rows()
