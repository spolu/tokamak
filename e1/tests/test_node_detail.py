"""Post hoc radial and timestep diagnostics use physical coordinates, not fitted rolls."""

import numpy as np
import pytest

from gyrofluid.node import detail


def test_separated_radial_phases():
    a = np.zeros((36, 16), complex)
    b = a.copy()
    a[0, 8] = 1
    a[1, 8] = 2
    b[0, 8] = -2
    b[1, 8] = 1j
    t = {r["band"]: r for r in detail.bands(a, b)}
    assert t["x0"]["power"] == pytest.approx(0.2)
    assert t["x0"]["ref_power"] == pytest.approx(0.8)
    assert t["x0"]["contribution"] == pytest.approx(-0.4)
    assert t["x1-35"]["deg"] == pytest.approx(90)
    assert t["x2-35"]["cos"] is None
    assert t["all"]["quadrature"] == pytest.approx(0.4)
    assert t["all"]["cos"] == pytest.approx(-0.4)
    assert t["all"]["coherence"] == pytest.approx(0.32**0.5)
    assert all(r["cos"] is None for r in detail.bands(a * 1.0e-14, b))


def test_same_peak_opposite_wave():
    y = np.arange(24) * np.pi / 12
    a = np.broadcast_to(np.cos(3 * y)[None, :, None], (36, 24, 16))
    b = np.broadcast_to(np.sin(7 * y)[None, :, None], a.shape)
    out = detail.comparison(2 + a, 2 - a, 2 + b, 7)
    assert (out["coarse_peak"], out["fine_peak"], out["kinetic_peak"]) == (3, 3, 7)
    assert out["whole"] == pytest.approx(-1)
    assert out["target"] is None
    assert out["coarse_share"] < 1.0e-28 and out["fine_share"] < 1.0e-28


def test_line_vs_cell_constraints():
    a = np.tile([1.0, 0.0, 3.0, 1.0], (2, 8, 1))
    a[0, 0, 0] = a[1, 1, 0] = -0.1
    a[1, 2:4, 2] = 0.75
    t = list(detail.constraint(a, np.ones(8)))
    assert t[0]["line_common"] == pytest.approx(-0.1)
    assert t[0]["i_line_ok"] == t[0]["e_line_ok"] == 1
    assert t[1]["i_line_ok"] == 0
    assert t[1]["i_Tpar_eV"] == pytest.approx(-50)
    assert all(r["cell_ok"] and r["cell_common"] > 0 for r in t)
