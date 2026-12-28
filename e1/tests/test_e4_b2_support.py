"""E4 counts check exact timestamps, not nearest kinetic neighbors."""

from importlib import import_module

import pytest

from forecast import moment13

support = import_module("results.E4-B2.support")
audit, count = support.audit, support.count


def indices(n):
    core = {
        "frame": list(range(n)),
        "time_s": [2e-6 * i for i in range(n)],
        "revision": ["a" if i < 50 else "b" for i in range(n)],
    }
    extended = {
        "fields_component_units": [[k, 0, moment13.UNITS] for k in moment13.M3],
        "missing": [],
    }
    kinetic = {k: v[::5] for k, v in core.items()}
    kinetic["species"] = ["elc", "ion"]
    return core, extended, kinetic


def test_support_includes_zero_but_never_forecasts_beyond_tail():
    # t=0,...,100. t=100 is observed but cannot predict a target.
    assert count(*indices(101)) == {
        "runs": 1,
        "frames": 101,
        "m3_targets": 100,
        "reset": 69,
        "four": 66,
        "kinetic_pairs": 21,
        "kinetic_targets": 20,
        "kinetic_reset": 13,
        "kinetic_four": 13,
        "kinetic_warm_at_exact_tail": 0,  # t=0 lacks eight observed frames.
    }
    assert count(*indices(136))["kinetic_warm_at_exact_tail"] == 1
    assert count(*indices(137))["kinetic_warm_at_exact_tail"] == 0
    counts = count(*indices(102))
    assert counts["kinetic_reset"] == 14 and counts["kinetic_four"] == 13
    assert counts["kinetic_warm_at_exact_tail"] == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [("frame", 6), ("revision", "b"), ("time_s", 1.01e-5), ("time_s", float("nan"))],
)
def test_refuse_shifted_kinetic_snapshot(key, value):
    core, extended, kinetic = indices(150)
    kinetic[key][1] = value
    with pytest.raises(ValueError, match="kinetic|Kinetic"):
        count(core, extended, kinetic)


def test_refuse_missing_m3_or_wrong_scope(tmp_path):
    core, extended, kinetic = indices(150)
    extended["missing"].append([moment13.M3[0], 10])
    with pytest.raises(ValueError, match="Missing M3"):
        count(core, extended, kinetic)
    with pytest.raises(ValueError, match="scope"):
        audit(tmp_path, {})
