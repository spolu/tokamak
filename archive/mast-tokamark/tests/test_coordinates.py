"""Check geometry gates, branch isolation, timing and weighting without MAST data."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def coord(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import coordinate_audit

    return coordinate_audit


def test_branch_separation_and_masked_round_trip(coord):
    r = np.linspace(0.3, 1.49, 120)
    psi = ((r - r[59]) / 0.61) ** 2
    # A discontinuity at the turn must not leak between branches.
    x = np.where(r[:, None] <= r[59], [100.0, 1.0], [1000.0, 2.0])
    x[10:20, 0] = np.nan
    x[102:106, 1] = np.nan
    out = coord.compare_grids(r, psi, x, np.ones(2))
    assert out["r"] < 1e-10 and out["rho"] < 1e-10
    assert out["retained"] == 1.0
    assert out["axis_split_r"] == r[59]
    for invalid, message in ((np.nan, "chord"), (psi[25], "nonmonotone")):
        bad = psi.copy()
        bad[26] = invalid
        with pytest.raises(coord.Exclude, match=message):
            coord.compare_grids(r, bad, x, np.ones(2))
    x[:50] = np.nan
    with pytest.raises(coord.Exclude, match="underobserved"):
        coord.compare_grids(r, psi, x, np.ones(2))


def test_lag_never_uses_future_or_wraps(coord, monkeypatch):
    t = np.arange(20) * 0.005
    r = np.linspace(0.3, 1.49, 120)
    x = np.ones((120, 2))
    seen = []

    class Geometry:
        def chord(self, r, z):
            return ((r - r[59]) / 0.61) ** 2

    def track(eq, i):
        seen.append(i)
        return Geometry()

    monkeypatch.setattr(coord, "mapping", track)

    def frame(index, lag):
        return coord.window({"time": t}, t[index], r, 0.015, x, np.ones(2), lag)

    frame(5, 1)
    frame(5, 2)
    with pytest.raises(ValueError, match="nonnegative"):
        frame(5, -1)
    with pytest.raises(coord.Exclude, match="missing_snapshot"):
        frame(0, 1)
    assert seen == [4, 3]


def test_equal_shot_weight_and_no_window_bootstrap(coord):
    rows = {(0, i): {"score": 1.0} for i in range(10)}
    rows[1, 0] = {"score": 3.0}
    out = coord.summarize(rows)
    assert out["shots"] == 2
    assert out["metrics"]["score"]["median"] == 2.0
    assert out["metrics"]["score"]["median_ci"] is None
