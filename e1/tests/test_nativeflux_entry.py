"""Verify the signed parallel traces and their Jacobian-dependent weak lifts."""

import numpy as np
import pytest

from gyrofluid.nativeflux import entry
from gyrofluid.spatial import cases


def test_recover_parallel_end_faces():
    rng = np.random.default_rng(2027)
    basis = cases._basis()
    x = rng.normal(size=(2, 17, 24, 4))
    j = rng.uniform(1, 3, size=(2, 16, 24, 8))

    # Lift from the two boundaries by evaluating the basis on a face.
    def lift(face, upper):
        nodes = cases._basis(4)[:, 4:] if upper else cases._basis(4)[:, :4]
        modal = face @ nodes.T / 4
        return (modal @ basis / j) @ basis.T / 8

    lower = lift(x[:, :-1], False)
    upper = lift(-x[:, 1:], True)
    q = lower + upper
    parts, error = entry.faces(q, j)
    assert error < 1e-14
    np.testing.assert_allclose(parts["lower_end"][:, 0], lower[:, 0], atol=2e-15)
    np.testing.assert_allclose(parts["upper_end"][:, -1], upper[:, -1], atol=2e-15)
    assert not parts["ends"][:, 1:-1].any()
    np.testing.assert_allclose(parts["z_interior"][:, 0], upper[:, 0], atol=2e-15)
    np.testing.assert_allclose(parts["z_interior"][:, -1], lower[:, -1], atol=2e-15)
    np.testing.assert_allclose(parts["z_interior"][:, 1:-1], q[:, 1:-1], atol=2e-15)
    _, wrong = entry.faces(q, np.ones_like(j))
    assert wrong > 0.01
    with pytest.raises(ValueError):
        entry.faces(q, -j)


def test_complex_projection_not_energy():
    u = np.array([3j, 1 + 1j])
    assert entry.rate(u, 1j * u) == 0
    assert entry.rate(u, 2 * u) == 4
    assert entry.norm2(u) == 11
