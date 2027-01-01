"""The inner-boundary challenge cannot silently drop a start or change times."""

import numpy as np
import pytest

from gyrofluid.inner import run


def test_roster():
    assert len(run.PANEL) == len(set(map(run.name, run.PANEL))) == 12
    assert {job[:3] for job in run.PANEL} == set(run.STARTS)
    assert sum((run.LAST - job[2]) * job[4] for job in run.PANEL) == 216000
    for start in run.STARTS:
        group = [q for q in run.PANEL if q[:3] == start]
        assert {j[-2:] for j in group} == {("G", 1000), ("V", 1000), ("V", 2000)}
        assert len(set(map(run.paths, group))) == 1
    assert len({p for j in run.PANEL for p in run.paths(j)}) == 10
    assert run.LAST == 16


@pytest.mark.parametrize("start", run.STARTS)
def test_clock_integrity(start):
    times = np.arange(start[2], 17) * 2e-6
    times[1:] += np.linspace(1e-10, 3e-9, len(times) - 1)

    def read(t):
        return run.clocks(start, "".join(f"{float(x)!r} \n" for x in t).encode())

    np.testing.assert_array_equal(read(times), times)
    for wrong in (
        times[1:],
        times[::-1],
        times + 2e-6,
        np.r_[times[0], times[:-1]],
        np.r_[times[:1], times[1] + 4e-8, times[2:]],
    ):
        with pytest.raises(ValueError):
            read(wrong)


def test_refusals_never_produce_endpoints():
    for code in (3, 4):
        assert "handoff.f64" not in run.outputs(code, 1)
        assert "handoff.f64" in run.outputs(code, 2)
        assert "final.f64" not in run.outputs(code, 2)
        assert ("failure.f64" in run.outputs(code, 2)) == (code == 3)
        assert ("timeout.f64" in run.outputs(code, 2)) == (code == 4)
    assert {
        "final.f64",
        "potential.f64",
        "density.f64",
        "edge.f64",
        "cuts.f64",
        "handoff.f64",
    } <= run.outputs(0, 11)
