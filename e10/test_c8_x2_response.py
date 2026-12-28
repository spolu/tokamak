"""Sensitivity, cadence and sign tests for the X2 readout; no private data."""

from types import SimpleNamespace

import numpy as np
import pytest

from e10 import c8_x1_score as one
from e10 import c8_x2_response as r
from e10 import c8_x2_score as score
from e10 import c8_x2_verify as check


def test_delay_and_cadence():
    t = np.cumsum([0, *np.linspace(1.95e-6, 2.05e-6, 16)])
    speed = np.zeros((4, 2, 17, 2, 6))
    speed[0, 0] = 100.0
    speed[0, 1] = np.arange(17)[:, None, None] * 20 + 200
    speed[2, 1] = 2
    k = -np.array([3, 4, 5]) * 10.0
    z = np.ones((4, 17, 2, 6, 3), complex)
    s = r.Series(z, speed, t, k)
    _, _, _, e, p, q = s.angles("step")
    np.testing.assert_allclose(e[:, 0, 0, 0], -3000 * np.diff(t))
    np.testing.assert_allclose(p[:, 0, 0, 0], -30 * (np.arange(16) * 20 + 200) * np.diff(t))
    np.testing.assert_allclose(q[:, 0, 0, 0], -60 * np.diff(t))
    z[0, 1:] = np.exp(1j * np.cumsum(e + p * (np.arange(16) >= 8)[:, None, None, None], axis=0))
    data = s.angles("step")
    first = r.aggregate(*(a[:1] for a in data))
    late = r.aggregate(*(a[8:] for a in data))
    assert late["projection"] == pytest.approx(1)
    assert late["direction"] == late["amplitude"] == 1 and not first["amplitude"]
    np.testing.assert_allclose(s.angles("net_path")[4], np.cumsum(p, axis=0))
    np.testing.assert_allclose(s.angles("net_initial")[4][:, 0, 0, 0], -6000 * t[1:])
    assert not np.allclose(s.angles("net_path")[4], s.angles("net_initial")[4])


def test_drive_repeat_can_block_perfect_prediction():
    p = np.array([0.1, -0.2])
    z = np.zeros_like(p)
    result = r.aggregate(np.ones_like(p), p, z, z, p, p / 4)
    assert result["loss_rule"] == 0 and result["projection"] == pytest.approx(1)
    assert result["resolved"] == result["amplitude"] == result["direction"] == 0
    none = r.aggregate(np.ones_like(p), z, z, z, z, z)
    assert none["projection"] == none["gain_vs_E"] == "undefined"
    assert none["amplitude"] == 0


def test_native_wave_and_pressure_sign():
    frames = np.random.default_rng(815).normal(size=(17, 9, 36, 24, 16))
    frames[:, :2] = (frames[:, :2] + 7) * 1e19
    frames[:, 6:8] = np.arange(36)[None, :, None, None] + 10.0
    ref = {"factor": np.ones((36, 24, 16)), "step": np.array([0.02, 0.04])}
    z = r.wave(frames)
    np.testing.assert_allclose(z[1] * z[0].conj(), one.checked_wave(frames[:2]), atol=1e-13)
    grid = SimpleNamespace(factor=ref["factor"], dx=0.02, dy=0.04)
    direct, velocities = check.extract(frames[0, ..., None] * np.sqrt(8), grid)
    np.testing.assert_allclose(direct, z[0].reshape(12, 3), atol=1e-13)
    for sp, sign in [("elc", -1), ("ion", 1)]:
        e, d = r.velocity(frames, ref, sp)
        assert e.shape == d.shape == (17, 2, 6)
        assert (d * sign > 0).all()
        measured = score.diagnostics(frames[0], ref)
        np.testing.assert_allclose(e[0], r.patch(measured["mean_vy"]))
        np.testing.assert_allclose(e[0].ravel(), velocities[:, 0])
        np.testing.assert_allclose(d[0].ravel(), velocities[:, 1 if sp == "elc" else 2])


@pytest.mark.parametrize("kind", ["step", "net_path", "net_initial"])
@pytest.mark.parametrize("sp", ["elc", "ion"])
def test_direct_phasors(kind, sp):
    rng = np.random.default_rng(42)
    grid = SimpleNamespace(dy=0.008)
    times = np.cumsum(rng.uniform(1.95e-6, 2.05e-6, size=17))
    z = rng.normal(size=(4, 17, 12, 3)) + 1j * rng.normal(size=(4, 17, 12, 3))
    u = rng.normal(size=(4, 17, 12, 3)) * 15000
    t = u[..., [0, 1 if sp == "elc" else 2]].transpose(0, 3, 1, 2)
    order = [2, 3, 0, 1]
    t[:, 1] *= one.COEF[sp]
    series = r.Series(
        z[order].reshape(4, 17, 2, 6, 3),
        t[order].reshape(4, 2, 17, 2, 6),
        times,
        -2 * np.pi * one.MODES / (24 * grid.dy),
    )
    trial = r.aggregate(*(v[8:] for v in series.angles(kind)))
    raw = np.concatenate(
        [check.interval(z, u, grid, times, sp, kind, j) for j in range(9, 17)], axis=1
    )
    for key, value in check.evaluate(raw).items():
        assert trial[key] == pytest.approx(value, rel=1e-10, abs=1e-12)


def test_two_shape_gate():
    rows = [
        {
            "mode": "pooled",
            "kind": "step",
            "side": side,
            "species": sp,
            "window": w,
            "resolved": 1,
            "amplitude": w == "late",
            "direction": True,
        }
        for side in r.SIDES
        for sp in r.SPECIES
        for w in r.WINDOWS
    ]
    assert all(v["delayed_recovery"] for v in r.decisions(rows).values())
    rows[-1]["amplitude"] = False
    assert not r.decisions(rows)["ion"]["delayed_recovery"]
    with pytest.raises(ValueError, match="Incomplete decision"):
        r.decisions(rows[:-1])
