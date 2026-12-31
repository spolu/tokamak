"""Guard the continuation grid, matched clocks, file roles and failure modes."""

from pathlib import Path

import numpy as np
import pytest

from gyrofluid.atlas import panel, run


@pytest.mark.parametrize("job", run.PANEL)
def test_exact_replay_clock_then_archive(job):
    _, _, first, last = job
    frames = np.arange(last + 1)
    times = frames * 2.0e-6
    replay = times[first] + 1.0e-9
    body = panel.schedule(job, frames, times, replay)
    clock = run.clocks(job, body)
    assert clock[0] == replay
    np.testing.assert_array_equal(clock[1:], times[first + 1 :])
    for value in (times[first + 1], np.nan, 0):
        with pytest.raises(ValueError):
            panel.schedule(job, frames, times, value)
    with pytest.raises(ValueError):
        panel.schedule(job, frames[::-1], times, replay)
    for malformed in (body[:-24], body + body, body.replace(body.splitlines()[1], b"nan")):
        with pytest.raises(ValueError):
            run.clocks(job, malformed)


def test_same_two_pilots_only():
    assert set(run.PANEL) == {
        ("00194", "radial", 5, 659),
        ("00194", "cold", 1, 659),
        ("00222", "radial", 7, 534),
        ("00222", "cold", 1, 534),
    }
    assert len({run.name(j) for j in run.PANEL}) == 4
    files = [f for j in run.PANEL for f in run.paths(j)]
    assert len(set(files)) == 10
    assert {f for f in files if f.parent == Path("geometry")} == {
        Path("geometry/00194.bin"),
        Path("geometry/00222.bin"),
    }
    assert run.SUB == 1000
    assert sum((j[-1] - j[-2]) * run.SUB for j in run.PANEL) == 2372000


def test_output_dispositions_are_disjoint():
    fixed = {"origin.f64", "trace.csv", "cuts.f64", "run.log"}
    assert run.outputs(0) == fixed | {"final.f64", "potential.f64"}
    assert run.outputs(3) == fixed | {"failure.f64"}
    assert run.outputs(4) == fixed | {"timeout.f64"}
    with pytest.raises(KeyError):
        run.outputs(2)
