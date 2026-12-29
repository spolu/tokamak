from dataclasses import replace

import numpy as np
import pytest

import shaping_dense as dense
from shaping_grid import grid


def test_lanes_cover_only_nonpilot_points():
    groups = [dense.lane(j) for j in range(8)]
    assert all(len(q) == 100 for q in groups)
    planned = [c for q in groups for c in q]
    assert len(set(planned)) == 800
    assert set(planned).isdisjoint(c for c in grid() if c.kind == "pilot")
    assert set(planned) == {c for c in grid() if c.kind != "pilot"}
    assert len([c for c in planned if c.kind == "test"]) == 16
    with pytest.raises(ValueError):
        dense.lane(8)


def test_no_point_substitution(tmp_path):
    c = dense.lane(0)[0]
    row = {"shape": c.shape, "kind": c.kind, "controls": list(c.controls)}
    for wrong in [
        replace(c, kind="pilot"),
        replace(c, kind="other"),
        replace(c, ip=(c.ip + 1) % 4),
    ]:
        with pytest.raises(ValueError, match="Point identity"):
            dense.load(tmp_path, wrong, row)


def test_admission_accounts_for_every_trajectory():
    report = dense.estimate([6] * 7 + [7.2], 17000)
    assert report["reserved_s"] == pytest.approx(16125.0)
    for times in ([6] * 7, [6] * 7 + [np.nan], [7] * 7 + [8]):
        with pytest.raises(ValueError):
            dense.estimate(times, 17000)
    with pytest.raises(ValueError):
        dense.estimate([6] * 7 + [7.2], 16125.0)
