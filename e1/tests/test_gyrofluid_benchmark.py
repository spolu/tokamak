"""Check the compressed four-moment path against full fields and the zero-fluctuation limit."""

import numpy as np
import pytest

from freerun import radial
from gyrofluid import benchmark as b
from gyrofluid import start


def test_compact_planes_reproduce_reference():
    rng = np.random.default_rng(42)
    g = {k: np.arange(n + 1) * d for k, n, d in zip("xyz", start.GRID, start.STEP, strict=True)}
    g["z"] -= np.pi
    g["x"] -= 0.04
    g.update(
        bmag=rng.uniform(1, 2, start.GRID),
        jacobgeo=rng.uniform(1, 2, start.GRID),
        b_i=rng.normal(size=(3, *start.GRID)),
    )
    q = rng.uniform(0.8, 1.2, size=(4, 2, 4, *start.GRID))
    q[:, :, 2] += 3
    phi = rng.normal(size=(4, *start.GRID))
    f = np.stack([start.denormalize(v, p) for v, p in zip(q, phi, strict=True)])
    compact = np.concatenate(
        [q[..., 8].transpose(0, 1, 3, 4, 2).reshape(4, -1), phi[..., 7:10].reshape(4, -1)], axis=1
    )
    native = radial.midplane(f, g, b.CELLS)
    geo = b.plane(compact, g)
    for k in ("fields", "exb", "grad_b", "weight"):
        np.testing.assert_array_equal(getattr(geo, k), getattr(native, k))
    compact[1, 0] = np.nan
    with pytest.raises(ValueError, match="Bad four"):
        b.plane(compact, g)


def test_laminar_time_drift_is_not_binormal_transport():
    t = np.arange(100)[:, None, None]
    x = np.ones((100, 9, 2, 24))
    x[:, 0] = 1e19 * (1 + t / 20)
    x[:, 1] = x[:, 0]
    x[:, 2:4] = 0
    x[:, 4:8] *= 1e30
    v = np.ones_like(x[:, 0]) * t
    p = radial.Plane(x, v, np.zeros((2, 24)), np.ones((2, 24)) / 24)
    flux, var = b.instantaneous(p)
    assert not np.any(flux) and not np.any(var)
    m, se, _, extra = b.window(p, 99)
    assert np.all(m["exb_turb"] > 0) and np.all(se["exb_turb"] > 0)
    np.testing.assert_array_equal(extra["gamma_y"], 0)
    with pytest.raises(ValueError, match="No such"):
        b.window(p, 100)
    with pytest.raises(ValueError, match="No such"):
        b.window(p, 98)


def test_shared_work_gate_cannot_admit_future_data():
    assert not set(start.PILOT).intersection(start.VALID)
    with pytest.raises(ValueError, match="Not a benchmark"):
        b.native(None, "test")
