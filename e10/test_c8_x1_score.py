"""Signed rotations, circular loss, repeated controls and the X1 two-shape decision."""

import numpy as np
import pytest

from e10 import c8_x1_score as s


def traveling(start, rotation):
    frame = np.zeros((2, 9, 36, 24, 16))
    y = np.arange(24) * (2 * np.pi / 24)
    theta = s.MODES[:, None] * y
    for j in range(2):
        cap = theta + start + j * rotation[:, None]
        # Distinct amplitudes, opposite sides of the phase cut, all three modes.
        n = 1e19 * (1 + np.einsum("k,ky->y", [0.02, 0.08, 0.04], np.cos(cap)))
        frame[j, :2] = n[None, :, None]
    return frame


def test_phase_wrap_and_sign():
    delta = np.array([-0.02, -0.04, -0.06])
    plus = traveling(0.6, -np.pi + delta / 2)
    minus = traveling(-0.5, np.pi - delta / 2)
    frozen = np.broadcast_to(delta, (2, 6, 3))
    weights = np.broadcast_to(np.array([1.0, 2.0, 3.0]), frozen.shape)
    rows = s.contrast("nt", "elc", plus, minus, (frozen, weights, frozen / 100))
    assert [r["terms"] for r in rows] == [36, 12, 12, 12]
    for r in rows:
        assert r["direction"] == r["amplitude"] == 1
        assert r["gain_vs_zero"] == pytest.approx(1)
        assert r["projection"] == pytest.approx(1)
        assert r["same_sign"] == r["terms"]
    assert rows[0]["loss_zero"] == pytest.approx(sum(r["loss_zero"] for r in rows[1:]))
    assert rows[0]["observed_deg"] == pytest.approx(
        np.degrees(np.sqrt(np.average(delta**2, weights=[1, 2, 3])))
    )


@pytest.mark.parametrize(
    ("factor", "direction", "amplitude"), [(1, 1, 1), (0.2, 1, 0), (-1, 0, 0), (0, 0, 0)]
)
def test_direction_is_not_amplitude(factor, direction, amplitude):
    d = np.linspace(-0.15, -0.01, 36)
    r = s.score(d * factor, d, np.ones_like(d), d / 1000)
    assert r["projection"] == pytest.approx(factor)
    assert r["direction"] == direction and r["amplitude"] == amplitude
    if factor == 0:
        assert r["gain_vs_zero"] == "undefined"
    if factor == -1:
        assert r["gain_vs_reverse"] == "undefined"


def test_both_shapes_and_repeats_required():
    a = np.full(36, -0.04)

    def row(side, species, repeat):
        return {
            "side": side,
            "species": species,
            "mode": "pooled",
            **s.score(a, a, np.ones_like(a), a * repeat),
        }

    rows = [
        row("nt", "elc", 0.001),
        row("pt", "elc", 0.3),
        row("nt", "ion", 0.002),
        row("pt", "ion", 0.003),
    ]
    assert s.decision(rows) == {
        "elc": {"direction": False, "amplitude": False},
        "ion": {"direction": True, "amplitude": True},
    }
    with pytest.raises(ValueError, match="Partial panel"):
        s.decision(rows[:-1])
    with pytest.raises(ValueError, match="Undefined phase"):
        s.checked_wave(np.zeros((2, 9, 36, 24, 16)))
