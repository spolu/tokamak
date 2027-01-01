from importlib import import_module

import numpy as np
import pytest

replays = import_module("results.E5.m-fghi.replays")


def test_power_is_per_signal_and_requires_all_cases():
    fields = replays.rules.POWER
    limits = {"edge": dict.fromkeys(fields, 0.3)}
    cases = []
    for i in range(16):
        a = {field: 1.0 for field in fields}
        b = a.copy()
        a["Te_rms"] = 1.2 if i < 10 else 1.0
        a["Ti_rms"] = 0.0 if i == 0 else 0.9
        a["E_t"], b["E_t"] = [0.6, 0.6], [1.0, 0.0]
        cases.append({"edge": {"A": a, "B": b}})
    rows = {r["signal"]: r for r in replays.power_tests("mf-h", cases, limits)}
    assert rows["Te_rms"]["median_abs_log_ratio"] == pytest.approx(2 * np.log(1.2))
    assert rows["Te_rms"]["pass"] == 0
    assert rows["E_t"]["median_abs_log_ratio"] == pytest.approx(np.log(1.2))
    assert rows["E_t"]["pass"] == 1
    assert rows["Ti_rms"]["supported"] == 15
    assert rows["Ti_rms"]["pass"] is rows["Ti_rms"]["median_abs_log_ratio"] is None
    cases[1] = None
    assert all(r["pass"] is None for r in replays.power_tests("mf-i", cases, limits))
    with pytest.raises(ValueError, match="16 warm"):
        list(replays.power_tests("mf-i", cases[1:], limits))
