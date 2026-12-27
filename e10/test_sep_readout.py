"""Synthetic checks of the E10-SEP-B predeclared response calculation."""

import numpy as np
import pytest

from . import sep_readout as analysis
from . import sep_trace as trace
from .sep import LY
from .surface import geometry
from .surface_check import SHELLS


def box():
    vol = np.ones((36, 24, 16), dtype=np.float32)
    return {
        "x": np.arange(37) / 300,
        "y": np.linspace(-LY / 2, LY / 2, 25),
        "z": np.linspace(-np.pi, np.pi, 17),
        "b_i": np.stack((vol, vol, vol)),
        "bmag": vol,
        "jacobgeo": vol,
        "B3": vol,
        "gij": np.stack([vol] * 6),
    }


def test_frozen_windows_and_gap():
    t = np.arange(17) * 2
    np.testing.assert_array_equal(t[analysis.WINDOWS["late"]], np.arange(18, 33, 2))
    np.testing.assert_array_equal(t[analysis.WINDOWS["early"]], np.arange(2, 17, 2))
    # Compare against full repeat spread, not half the range or an estimate per frame.
    assert analysis.odd_change(4, 6, 2.9, 0.2)["decline"] == 0
    assert analysis.odd_change(4, 6, 2.7, 0.2)["decline"] == 1
    assert analysis.odd_change(6, 4, -1.0, 0.2)["reversed"] == 1
    assert analysis.odd_change(-5, -1, -9.0, 0.2)["reversed"] == 0


def test_all_reference_combinations_and_radial_averages():
    x = np.arange(1, 35)
    q = {
        ("nt", "d0"): x,
        ("nt", "d1"): x + 2,
        ("nt", "phase"): x - 3,
        ("pt", "d0"): 2 * x,
        ("pt", "d1"): 2 * x + 4,
        ("pt", "phase"): 2 * x - 12,
    }
    stats = {r["region"]: r for r in analysis.contrasts(q)}
    assert stats["closed"]["A_mean"] == -7
    assert stats["open"]["A_mean"] == -24
    assert stats["x11"]["A_min"] == -15 and stats["x11"]["A_max"] == -9
    assert stats["x12"]["B"] == -3 and stats["x12"]["outside"] == 1
    assert stats["open"]["A_negative"] == 4
    q["pt", "phase"] = x[:11]
    with pytest.raises(ValueError):
        list(analysis.contrasts(q))


def test_full_faces_and_interior_are_distinct():
    rng = np.random.default_rng(16)
    geo = box()
    g = geometry(geo, SHELLS)
    dk = trace.deck_winding(1.8, -0.6, geo["x"][:13], geo["z"])[:, -1] * 3 / (2 * np.pi)
    state = np.zeros((1, 9, 36, 24, 16, 8))
    state[:, 1, ..., 0] = rng.normal(2, 0.25, (36, 24, 16)) * 1e20
    state[:, 8] = rng.normal(size=state[:, 8].shape)
    state[:, 4:8, ..., 0] = 1e28
    high = trace.face(state[:, 8, :12, :, -1], 1)
    scores = []
    for arm, offset in [("d0", 0.0), ("phase", 0.5)]:
        target = trace.project(high, dk + offset)
        state[:, 8, :12, :, 0, :] = 0
        state[:, 8, :12, :, 0][:, ..., [0, 1, 2, 4]] = target * np.sqrt(8)
        dg = np.broadcast_to(state, (17, *state.shape[1:]))
        scores.append(analysis.reduce_case(dg, geo, "00225", arm))
        with pytest.raises(ValueError, match="boundary mismatch"):
            analysis.face_check(dg[:, 8], geo, -0.6, "d0" if offset else "phase")
    assert g["closed"].sum() == 11
    (a, profiles_a, h), (b, profiles_b, _) = scores
    assert max(h["face"]) < 1e-10
    assert min(h["bad_ne"]) == 36 * 24 * 16
    for k in a:
        assert a[k] == b[k]
    for key in profiles_a:
        if key[1] == "interior":
            np.testing.assert_array_equal(profiles_a[key], profiles_b[key])
    assert not np.allclose(profiles_a["all", "shell", "G"], profiles_b["all", "shell", "G"])
    np.testing.assert_array_equal(
        profiles_a["all", "shell", "G"][11:], profiles_b["all", "shell", "G"][11:]
    )
