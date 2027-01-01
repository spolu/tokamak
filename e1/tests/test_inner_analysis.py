"""Paired clocks, Nyquist amplitude, line feasibility and failed-acceptance behavior."""

import numpy as np
import pytest

from gyrofluid.geometric.reference import HATS
from gyrofluid.inner import audit, dynamics, feasibility, ledgers


def test_no_mode_rotation_or_double_nyquist():
    y = np.arange(24)[None, :, None]
    a = np.broadcast_to(
        5 + 3 * (-1.0) ** y + np.sqrt(2) * np.cos(11 * np.pi * y / 12), (36, 24, 16)
    )
    b = 10 - a
    v, rows = dynamics.overlap(a, b)
    assert v["peak"] == 12
    assert v["peak_share"] == pytest.approx(0.9)
    assert v["rms"] == pytest.approx(np.sqrt(10))
    assert rows[-1]["amp"] == pytest.approx(3.0)
    assert rows[10]["amp"] == pytest.approx(1.0)
    assert rows[10]["signed"] == pytest.approx(-1.0)
    assert v["relative"] == pytest.approx(2.0)


def test_paired_missing_and_corrected_controls():
    req = ("00194", "radial", 4, "V", 2000)
    controls = [
        {"run": "00194", "arm": "radial", "frame": i, "prior_time_us": 2 * i, "ok": int(i < 7)}
        for i in [5, 6, 7]
    ]
    state = {"amp": 1.0, "signed": 0.5, "ref": 1.0, "time_us": 10, "physical": 1}
    base = {5: state, 6: state | {"time_us": 12}}
    v = {5: state | {"amp": 0.5, "signed": 0.41}, 7: state | {"time_us": 14}}
    a, b, c = dynamics.compare(req, base, v, controls)
    assert a["preserved"] == 1
    assert b["preserved"] == 0 and not b["available"]
    assert c["preserved"] is None and not c["baseline_ok"]
    v[5]["signed"] = 0.39
    assert dynamics.compare(req, base, v, controls)[0]["preserved"] == 0
    v[5]["time_us"] = 10.001
    with pytest.raises(ValueError):
        dynamics.compare(req, base, v, controls)


def test_cold_crossing_uses_strictly_greater_and_complete_end():
    req = ("00194", "cold", 0, "V", 1000)
    ref = dict(enumerate(np.arange(17) * 0.002))
    short = dynamics.onset(req, dict(list(ref.items())[:-1]), ref)
    assert short["strong"] == 6 and short["onset_pass"] == 0
    full = dynamics.onset(req, ref, ref)
    assert full["onset_pass"] == 1 and full["lag_strong"] == 0


def test_step_ends_and_first_accepted_event():
    t = [0.0, 2.0e-6, 4.01e-6]
    assert audit.seconds(t, 3000, 2000) == pytest.approx(3.005e-6)
    assert audit.seconds(t, 4000, 2000) == t[2]
    with pytest.raises(ValueError):
        audit.seconds(t, 4001, 2000)
    fields = [
        "step",
        "touched",
        "shared",
        "energy",
        "joint",
        "gauss_bad",
        "mass_rel",
        "energy_rel",
        "stage_corners",
        "stage_active",
        "moved",
        "exchange",
        "corners",
        "faces",
        "active_corners",
        "active_faces",
    ]
    a = np.zeros(4, dtype=[(k, float) for k in fields])
    a["step"] = np.arange(4) * 1000
    a["touched"][2:] = 1
    a["stage_corners"][2:] = 3
    a["stage_active"][3] = 2
    inner = dict.fromkeys(
        ("touched", "shared", "energy", "joint", "gauss_bad", "moved_n", "moved_h"), 0
    )
    inner.update(touched=1, first=1000)
    parent = {
        "corner": 3,
        "active": 2,
        "moved": 0.0,
        "exchange": 0,
        "strict_step": 1000,
        "hybrid_step": 2999,
    }
    full, active = ledgers.history(a, 1000, 3000, inner, parent)
    assert full.tolist() == [True, True, False, False]
    assert active.tolist() == [True, True, True, False]


def test_line_vs_cell_feasibility():
    u = np.tile([1.0, 0.0, 2.0, 1.0], (2, 8, 1))
    u[0, :2, 0] = [-0.1, 1.0]
    u[1, :2, 0] = [1.0, -0.1]
    raw = HATS @ u
    assert raw[..., 0].min() > 0
    assert feasibility.witness(raw, np.ones(8), vertices=True, block=2) is None
    fixed, line, charge, margin = feasibility.witness(raw, np.ones(8), vertices=True, block=8)
    np.testing.assert_allclose(fixed.sum(1), raw.sum(1), atol=1.0e-14)
    assert max(line, charge) < 1.0e-14 and margin > 0


def test_bad_energy_totals_fail_without_density_failure():
    u = np.tile([1.0, 0.0, 2.0, 1.0], (2, 8, 1))
    u[1, :2, 2] = 0.75
    assert feasibility.witness(u, np.ones(8), vertices=False, block=2) is None
    assert feasibility.witness(u, np.ones(8), vertices=False, block=8) is not None
    u[1, :, 2] = 0.75
    assert feasibility.witness(u, np.ones(8), vertices=False, block=8) is None
