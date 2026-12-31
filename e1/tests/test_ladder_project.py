"""Independent checks of the native gyrotropic projection and its admission gates."""

import numpy as np
import pytest
from e0.physics import EV, MASS, moments
from numpy.polynomial import Polynomial

from gyrofluid.ladder import project as p


def test_first_four_reproduce_e0_dg_with_nonuniform_geometry():
    rng = np.random.default_rng(744)
    mass = MASS["elc"]
    speed = np.sqrt(p.T0 * EV / mass)
    geom = rng.uniform(-0.02, 0.02, size=(2, 1, 2, 8))
    geom[..., 0] = 4
    jac = 2 * geom
    bmag = geom[..., ::-1].copy()
    bmag[..., 0] = 3
    f = rng.normal(size=(*geom.shape[:-1], 12, 8, 48)) * mass * p.N0
    f[..., 0] = 10
    vm = rng.uniform(0.1, 1, size=(12, 8, 4)) * [speed, speed, p.T0 * EV, p.T0 * EV]
    dv = (0.12, 0.18)
    ref = moments(f, vm, dv, bmag, jac, mass)
    full, means = p.integrate(f, p.weights(vm, dv, mass))
    for i, (power, j) in enumerate(p.POWERS[:4]):
        expected = ref[p.NATIVE[i]] / (p.N0 * speed ** (power + 2 * j) * 2**j)
        np.testing.assert_allclose(p.physical(full[..., i, :], j, bmag, jac), expected, atol=1e-14)
    np.testing.assert_allclose(full[..., 0, :], means[..., 0, :], atol=1e-14)


def test_mapped_polynomial_all_orders_and_hidden_mixed_mode():
    assert [sum(a + 2 * b <= n for a, b in p.POWERS) for n in (2, 3, 4, 5)] == [4, 6, 9, 12]
    np.testing.assert_array_equal(np.sort(p.MODES.ravel()), np.arange(48))
    mass = MASS["ion"]
    energy = p.T0 * EV
    speed = np.sqrt(energy / mass)
    # Normalized velocity 2+x; magnetic moment / energy 1+y/2. f = P2(x)*y.
    vm = np.array([[[2 * speed, speed / np.sqrt(3), energy, 0.5 * energy / np.sqrt(3)]]]) * np.sqrt(
        2
    )
    f = np.zeros((1, 1, 1, 48))
    f[..., 36] = 2 / np.sqrt(15) * 2 * mass * p.N0 / np.pi
    full, means = p.integrate(f, p.weights(vm, (1, 1), mass))
    np.testing.assert_array_equal(means, 0)

    def integral(poly):
        antiderivative = poly.integ()
        return antiderivative(1) - antiderivative(-1)

    x = Polynomial([0, 1])
    expected = [
        integral((2 + x) ** a * (3 * x * x - 1) / 2) * integral((1 + x / 2) ** j * x)
        for a, j in p.POWERS
    ]
    np.testing.assert_allclose(full[0, :, 0], expected, atol=1e-13)
    np.testing.assert_allclose(full[0, :6], 0, atol=1e-13)
    assert full[0, p.POWERS.index((2, 1)), 0] > 0


def test_b_squared_exact_projection_before_weak_division():
    # N = x, B = 2+x, J = 1. P1[x*(2+x)^2] = 4/3 + (4+3/5)x.
    one, x = np.eye(8)[:2] * np.sqrt(8)
    x /= np.sqrt(3)
    np.testing.assert_allclose(
        p.physical(x, 2, 2 * one + x, one), 4 / 3 * one + 4.6 * x, atol=1e-14
    )


def test_disagreeing_slope_rejects_even_when_means_match():
    reference = np.ones((3, 8))
    changed = reference.copy()
    changed[1, 5] += 1e-6
    with pytest.raises(ValueError, match="Native validation failed"):
        p.compare(changed, reference)


@pytest.mark.parametrize("marker", ["STOP", "HOLD"])
def test_parent_stop_and_changed_digest(tmp_path, marker):
    native = tmp_path / "native"
    native.mkdir()
    name = f"{p.STEM}-cmag.gkyl"
    (native / name).write_bytes(b"abc")
    proof = {name: {"bytes": 3, "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="digest"), p.checked(native, proof, "cmag"):
        pytest.fail("Corrupt data admitted")
    (tmp_path / marker).touch()
    with pytest.raises(RuntimeError, match="Stopped"), p.checked(native, proof, "cmag"):
        pytest.fail("Stop marker ignored")
