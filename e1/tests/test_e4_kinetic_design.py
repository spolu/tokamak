"""Sparse initialization must not change the 2 µs forecast step or expose future data."""

import pytest
from results.E4.kinetic.design import audit, census, origins

from forecast import moment13


def indices(n):
    core = {
        "frame": list(range(n)),
        "time_s": [2e-6 * i for i in range(n)],
        "revision": ["a" if i < 120 else "b" for i in range(n)],
    }
    extended = {
        "fields_component_units": [[k, 0, moment13.UNITS] for k in moment13.M3],
        "missing": [],
    }
    kinetic = {k: v[::5] for k, v in core.items()}
    kinetic["species"] = ["elc", "ion"]
    return core, extended, kinetic


@pytest.mark.parametrize("shift", range(5))
def test_paired_origins(shift):
    n = 301 + shift
    plan = origins(*indices(n))
    assert plan.train == tuple(range(0, n - 1, 5))
    assert plan.reset == tuple(range(35, n - 1, 5))
    assert plan.four == tuple(range(35, n - 4, 5))
    assert plan.warm == 200 and plan.shift == shift
    assert plan.warm + 100 == n - 1 - shift


def test_reject_broken_support_not_nearest_neighbor(tmp_path):
    with pytest.raises(ValueError, match="scope"):
        audit(tmp_path, {})
    with pytest.raises(ValueError, match="warm"):
        origins(*indices(199))
    core, extended, kinetic = indices(300)
    kinetic["frame"][10] -= 1
    with pytest.raises(ValueError, match="coverage"):
        origins(core, extended, kinetic)


def test_paired_repetition_count_includes_startup():
    panel = [origins(*indices(n)) for n in (301, 304, 309)]
    result = census(panel, steps=500)
    assert result == census(panel, steps=500)
    assert result["sampled"] == 4_000
    assert result["distinct"] == sum(len(r.train) for r in panel)
    assert 60 < result["padded"] < 200
