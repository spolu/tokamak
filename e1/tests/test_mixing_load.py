"""Verify assembly by physical-space trilinear loads, including the periodic join."""

import numpy as np

from gyrofluid.geometric.reference import HATS
from gyrofluid.mixing import load, visible
from gyrofluid.slope import ledger


def test_node_deposition():
    rng = np.random.default_rng(42)
    geo = rng.uniform(0.25, 2.0, (2, 16, 8, 20))
    n = rng.normal(size=(2, 16, 24, 8))
    y = np.arange(24)
    assembled = np.zeros((17, 24))
    cell = (n * geo[:, :, None, :, 0]) @ HATS.T / 8
    for bit in range(8):
        x = 1 - (bit & 1)
        z = bit >> 2
        assembled[z : z + 16] += np.roll(cell[x, :, :, bit], (bit >> 1) & 1, axis=1)
    direct = assembled @ np.exp(-2j * np.pi * y * 11 / 24) * np.sqrt(2) / 24
    np.testing.assert_allclose(load.deposit(geo, ledger.harmonic(n)), direct, atol=2.0e-15)


def test_uniform_drift_preserves_null():
    rng = np.random.default_rng(442)
    geo = rng.uniform(0.25, 2.0, (2, 16, 8, 20))
    geo[..., 0] = geo[:, :, (np.arange(8) & ~2), 0]
    p, w = load.projectors(geo)
    u = rng.normal(size=(16, 8)) + 1j * rng.normal(size=(16, 8))
    # Uniform across x, possibly different at distinct z cells and Gauss layers.
    speed = np.tile(np.repeat(rng.normal(size=(16, 2)), 2, axis=1), 2)
    projected = (p @ u[..., None])[..., 0]
    np.testing.assert_allclose(load.binormal(w, speed * projected), 0, atol=5.0e-13)
    speed[:, 4:] *= -1
    assert np.linalg.norm(load.binormal(w, speed * projected)) > 1.0e-3
    states = u.reshape(16, 2, 4).transpose(1, 0, 2)[:, :, [0, 1, 0, 1, 2, 3, 2, 3]]
    selected, _ = visible.split(geo, states)
    np.testing.assert_allclose(
        selected[:, :, load.SITES].swapaxes(0, 1).reshape(16, 8), projected, atol=2.0e-15
    )
