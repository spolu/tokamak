"""E10-SEP-C: comparisons and synthetic face, clock and completeness controls."""

from itertools import product

import numpy as np
import pytest

from . import sep_phase as phase
from . import sep_readout as analysis
from . import sep_turn as turn
from . import sep_turn_operator as op
from . import sep_turn_report as report
from .surface import drift, geometry
from .surface_check import SHELLS
from .test_sep_readout import box
from .test_sep_turn import manufactured


def test_preference_and_reversal_are_distinct():
    # A decrease is not evidence that the alternation disappeared.
    q = report.change(0.10, 0.12, 0.8, -0.25, 1e-6)
    assert q["lower"] == q["loss"] == q["reversed"] == 1
    assert q["smaller_absolute"] == 0
    q = report.change(-1, 0, 0.3, -2, 1e-6)
    assert q["lower"] == 1 and q["loss"] == q["reversed"] == 0
    # Equality at the full repeat gap plus tolerance must fail.
    assert report.change(4, 6, 50, 2.75, 0.25)["loss"] == 0
    assert report.change(4, 6, -50, 2.74, 0.25)["loss"] == 1
    with pytest.raises(ValueError):
        report.change(1, 1, 1, np.nan, 0.25)


def test_all_modes_and_closed_minus_open():
    data = {}
    for branch, v in zip(report.SCENARIOS, (1, 3, 5, 7), strict=True):
        data[branch] = {}
        for w, f in product(analysis.WINDOWS, analysis.TOL):
            data[branch][w, f, "closed"] = {"k3": v, "k4": -2 * v, "k5": 4 * v}
            data[branch][w, f, "open"] = {"k3": 3, "k4": 9, "k5": 0}
    rows = list(report.contrasts(data))
    assert len(rows) == 144
    (r,) = [
        r
        for r in rows
        if (r["window"], r["metric"], r["region"], r["term"])
        == ("late", "phi", "closed_minus_open", "P")
    ]
    assert [r[k] for k in ("A0", "A1", "A", "B", "C", "change")] == [-3, -1, -2, 1, 3, 5]
    del data["turn"]
    with pytest.raises(ValueError):
        list(report.contrasts(data))


def test_nt_minus_pt_and_four_controls():
    # Mode tests share data here only to check the decision logic.
    x = np.arange(1, 35) - 12
    data = {(s, k): x.copy() if s == "nt" else np.zeros(34) for s, k in report.ARMS}
    data["nt", "d1"] += 1
    data["pt", "d0"] += 2
    data["pt", "phase"] += 20
    base = {r["region"]: r for r in report.shaping(data)}
    assert base["x11"]["C"] == -1 and base["x12"]["C"] == 0
    assert base["closed"]["A_min"] == -8 and base["closed"]["A_max"] == -5
    assert base["open"]["B"] == -9

    def classify():
        rows = [
            {"window": w, "support": z, "metric": f, **r}
            for w, z, f in product(analysis.WINDOWS, report.SUPPORT, report.METRICS)
            for r in report.shaping(data)
        ]
        outcomes = list(report.crossover(rows))
        assert len(outcomes) == 24
        flags = {tuple(r[k] for k in ("all_A", "B", "C", "retained", "lost")) for r in outcomes}
        assert len(flags) == 1
        return flags.pop()

    assert classify() == (1, 0, 1, 1, 0)
    data["pt", "turn"] += 11  # Exactly zero open mean does not pass.
    assert classify() == (1, 0, 0, 0, 1)
    data["nt", "d1"] += 5  # Three control pairs pass; the fourth ties at zero.
    assert classify() == (0, 0, 0, 0, 0)
    data["pt", "turn"] -= 11
    assert classify() == (0, 0, 1, 0, 0)
    del data["pt", "turn"]
    with pytest.raises(ValueError):
        list(report.shaping(data))


@pytest.mark.parametrize("sid", (phase.NT, phase.PT))
def test_full_turn_projection_and_rate(sid):
    delta = phase.SHAPES[sid]
    geo = box()
    geo["z"] = np.linspace(-np.pi + 5e-11, np.pi - 5e-11, 17)
    geo["x"] = np.arange(37) / 300
    state = manufactured(delta, lambda s: 2 * s)
    state[1] *= 1e20
    dg = np.broadcast_to(state, (17, *state.shape))
    _, profiles, health = analysis.reduce_case(dg, geo, sid, "turn")
    a, b, c = turn.require_turn(state[8], op.matrices(delta))
    np.testing.assert_allclose(health["face"], c, atol=1e-12)
    np.testing.assert_allclose(health["opposite_face"], min(a, b), atol=1e-12)
    for branch in ("d0", "phase", "unknown"):
        with pytest.raises(ValueError):
            analysis.face_check(dg[:1, 8], geo, delta, branch)

    # Real-space rates using both derivative choices on the very same fields.
    g = geometry(geo, SHELLS)
    n, phi = state[[1, 8], 1:-1, :, :, 0].transpose(0, 1, 3, 2) / np.sqrt(8)
    n = (n - n.mean(-1, keepdims=True)) / 1e20
    full = (n * drift(phi, g, "turn")[0]).mean(-1) * g["measure"]
    half = (n * drift(phi, g, "deck")[0]).mean(-1) * g["measure"]
    assert not np.allclose(full[:11, 0], half[:11, 0])
    np.testing.assert_allclose(profiles["late", "shell", "G"], full.sum(-1))
    np.testing.assert_allclose(profiles["late", "interior", "G"], half[:, 2:14].sum(-1))
    np.testing.assert_allclose(profiles["late", "shell", "G"][11:], half[11:].sum(-1))


def test_incomplete_or_stopped_panel(tmp_path):
    root, receipts, dest = (tmp_path / p for p in ("root", "receipts", "report"))
    root.mkdir()
    (root / "verified.json").write_text("{}")
    with pytest.raises(ValueError, match="eight arms"):
        report.main(root, receipts, dest)
    (root / "STOP").symlink_to(tmp_path / "missing")
    with pytest.raises(RuntimeError, match="Hold"):
        report.main(root, receipts, dest)
    assert not dest.exists()
