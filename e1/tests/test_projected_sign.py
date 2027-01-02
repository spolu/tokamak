import numpy as np
import pytest

from gyrofluid.projected import penalty, reference, score, sign


def test_lift_weighting():
    rng = np.random.default_rng(42)
    geo = np.ones((2, 16, 8, 20))
    geo[..., 0] = rng.uniform(0.5, 1.5, size=(2, 16, 8))
    data = np.ones((2, 2, 16, 24, 8, 4))
    data[..., 0] += rng.uniform(0.0, 0.2, size=data[..., 0].shape)
    data[..., 1] = 0.0
    data[..., 2] = 2.0
    phi = rng.random(data.shape[1:-1])
    h = sign.penalty(geo, data, phi)
    n = score.polynomial(np.tile(data[0, ..., 0], (18, 1, 1, 1)))[:2]
    action = sign.power(n, n, h[..., 1], geo[..., 0])
    assert action["identity"] < 1.0e-12
    assert action["weighted"] < 0
    with pytest.raises(ValueError):
        sign.identity(h[..., 1], np.ones((2, 16, 8)))


def test_harmonic_mixing():
    # A and B have opposite amplitudes around a nonzero radial jump.
    # A positive speed peaks where the density jump is smallest.
    theta = 2 * np.pi * 11 * np.arange(24) / 24
    state = np.ones((2, 2, 16, 24, 8, 4))
    state[..., 1] = 0.0
    state[..., 2] = 2.0
    state[0, 0, ..., 0] = 2 + 0.1 * np.cos(theta)[None, :, None]
    geo = np.ones((2, 16, 8, 20))
    geo[..., 6:12] = 0.0
    phi = (
        np.ones(state.shape[1:-1])
        * (1.0 - 0.6 * np.cos(theta))[None, None, :, None]
        * reference.BASIS[2]
    )
    n = score.polynomial(np.tile(state[0, ..., 0], (18, 1, 1, 1)))
    tables = {"dissipation": [], "speed": []}
    penalty.measure({}, geo, state, phi, n, tables)
    entries = {r["term"]: r for r in tables["speed"]}
    assert entries["actual"]["weighted"] > 0
    assert entries["mean_speed"]["weighted"] < 0
    assert entries["mean_jump"]["weighted"] == pytest.approx(-6 * entries["mean_speed"]["weighted"])
    assert abs(entries["product"]["weighted"]) < 1.0e-10
    assert tables["dissipation"][0]["all"] < 0
    assert tables["dissipation"][0]["k11"] > 0


def test_coefficient_crosses():
    geo = np.ones((2, 16, 8, 20))
    phi = np.broadcast_to(reference.BASIS[1], (2, 16, 24, 8)).copy() * 0.001
    phi[1] *= -1
    n = np.zeros((2, 16, 8), complex)
    n[..., 1] = 1
    n[0, :, 4] = 1
    n[1, :, 4] = -1
    measured = n.copy()
    measured[..., 1] *= -1
    t = {"crosses": []}
    sign.cross({}, geo, (n, phi), (measured, 2 * phi), t)
    a = t["crosses"]
    assert len(a) == 8
    for r in a:
        assert r["positive_z"] == (0 if r["native_x"] else 16)
        assert r["to_xy_us"] == pytest.approx(
            a[0]["to_xy_us"] * (-1) ** r["native_x"] * (1 + r["native_velocity"])
        )
