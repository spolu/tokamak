from types import SimpleNamespace

import numpy as np
import pytest

from gyrofluid import start
from gyrofluid.geometric.reference import SIGNS
from gyrofluid.twist import fields, jump, tendency


def test_corner_gradient():
    x, y, z = SIGNS.T
    nodal = 1.5 + 2 * x - 3 * y - z + 0.25 * x * y + 1.25 * x * z
    for axis, expected in [
        (0, 2 + (0.25 * y + 1.25 * z) / np.sqrt(3)),
        (2, -1 + 1.25 * x / np.sqrt(3)),
    ]:
        np.testing.assert_allclose(
            jump.gradients(axis) @ nodal,
            expected * 2 / start.STEP[axis],
            rtol=2.0e-15,
            atol=2.0e-13,
        )


def test_centered_face_flux():
    freq = 2 * np.pi * 4 / 24
    angle = freq * np.arange(24)
    f = np.broadcast_to(np.cos(angle)[None, :, None], (12, 24, 8))
    j = np.broadcast_to(np.linspace(1.0, 2.0, 12)[:, None], (12, 8))
    rate = jump.divergence(f, j)
    expected = np.sin(angle) * np.sin(freq) * start.CS * 1.0e-6 / (j[:, :1] * start.STEP[1])
    np.testing.assert_allclose(rate, expected, rtol=5.0e-14, atol=2.0e-14)
    np.testing.assert_allclose(rate.sum(axis=1), 0.0, atol=1.0e-14)


def test_rate_bookkeeping():
    a = np.full((36, 16), 1.0 - 2j)
    r = np.zeros((len(tendency.NAMES), 36, 16), complex)
    for k, v in {
        "total": 2 + 3j,
        "loss": -1,
        "electric_x": 6 + 3j,
        "jump_x": 4,
        "penalty_z": -3,
    }.items():
        r[tendency.NAMES.index(k)] = v * a
    q = tendency.project(a, r)
    assert (
        q["total"] == 2.0 and q["phase_rad_us"] == 3.0 and q["jump"] == 4.0 and q["residual"] == 0.0
    )
    r[0] *= -1
    with pytest.raises(ValueError):
        tendency.project(a, r)


def test_intermediate_clock(tmp_path):
    a = np.ones((36, 16, 24))
    mode = np.rec.fromarrays(
        [np.repeat([0, 250, 500, 750, 1000, 1250], 2), np.zeros(12)], names="step,ne"
    )
    lane = SimpleNamespace(
        path=tmp_path,
        req=("00194", "cold", 0, "C", 1000),
        trace=np.rec.fromarrays([[0.0, 0.0]], names="ne_rms"),
        density=np.stack([a.swapaxes(1, 2)] * 2),
        modes=mode,
        it=1250,
        receipt={"exit": 3},
    )
    np.stack([a] * 4).tofile(tmp_path / "quarters.f64")
    assert set(fields.quarter_samples(lane)) == set(range(6))
    lane.receipt["exit"] = 4
    np.stack([a] * 3).tofile(tmp_path / "quarters.f64")
    assert set(fields.quarter_samples(lane)) == set(range(5))
