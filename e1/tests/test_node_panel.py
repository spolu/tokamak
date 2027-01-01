"""Paired maps change the field only. Keep the four earlier starts and both clocks."""

import itertools
from pathlib import Path

import pytest

from gyrofluid.inner import run as previous
from gyrofluid.node import run


def test_paired_roster():
    starts = {
        ("00194", "cold", 0),
        ("00194", "radial", 4),
        ("00222", "cold", 0),
        ("00222", "radial", 6),
    }
    assert len(run.PANEL) == len(set(map(run.name, run.PANEL))) == 16
    assert set(run.PANEL) == {
        (*start, arm, step) for start, arm, step in itertools.product(starts, "CN", (1000, 2000))
    }
    assert sum((run.LAST - r[2]) * r[-1] for r in run.PANEL) == 324000
    assert {p for j in run.PANEL for p in run.paths(j)} == {
        p for j in starts for p in previous.paths(j)
    }
    for j in run.PANEL:
        assert run.paths(j)[0] == Path("input", f"{j[0]}_{j[1]}.bin")
        assert run.paths(j) == previous.paths((*j[:3], "B", j[-1]))
        content = "".join(f"{i * 2.0e-6!r}\n" for i in range(j[2], 17)).encode()
        assert len(run.clocks(j, content)) == 17 - j[2]
        with pytest.raises(ValueError):
            run.clocks(j, content.splitlines(keepends=True)[0])
        with pytest.raises(ValueError):
            run.clocks((*j[:3], "R", j[-1]), content)
        with pytest.raises(ValueError):
            run.clocks((*j[:4], 500), content)


@pytest.mark.parametrize(
    "code,end", [(0, {"final.f64", "potential.f64"}), (3, {"failure.f64"}), (4, {"timeout.f64"})]
)
def test_state_evidence(code, end):
    files = {
        "origin.f64",
        "density.f64",
        "trace.csv",
        "cuts.f64",
        "edge.f64",
        "modes.csv",
        "run.log",
    }
    assert run.outputs(code, 2) == files | end | {"handoff.f64"}
    if code:
        assert run.outputs(code, 1) == files | end
