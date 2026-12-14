import numpy as np
import pytest
from numpy.testing import assert_allclose

from e0 import physics as p


def constant(shape, value):
    arr = np.zeros((*shape, 8))
    arr[..., 0] = np.sqrt(8) * value
    return arr


def test_weak_product_and_division():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(11, 8))
    b = rng.normal(0, 0.01, size=a.shape)
    b[:, 0] = 4
    z = p.multiply(a, b)
    assert_allclose(z[:, 0], np.sum(a * b, axis=1) / np.sqrt(8))
    assert_allclose(p.weak_divide(z, b), a, atol=1e-14)
    b[:, 1] = 9
    limited = p.weak_divide(a, b)
    assert_allclose(limited[:, 1:], 0, atol=1e-14)
    assert_allclose(limited[:, 0], np.sqrt(8) * a[:, 0] / 4)


def test_phase_integral_uniform_mapped_box():
    # Constant F = 1 on [-1,3] x [0,2]. J=2, B=5, m=2;
    # n=(2*pi/m)*integral(F)/J, T_parallel/m=(vmax-vmin)^2/12.
    space = (2, 3, 2)
    f = np.zeros((*space, 12, 8, 48))
    f[..., 0] = np.sqrt(32.0)
    dv = (4 / 12, 2 / 8)
    vmap = np.empty((12, 8, 4))
    vmap[..., 0] = np.sqrt(2) * (-1 + dv[0] * (np.arange(12)[:, None] + 0.5))
    vmap[..., 1] = dv[0] / np.sqrt(6)
    vmap[..., 2] = np.sqrt(2) * dv[1] * (np.arange(8) + 0.5)
    vmap[..., 3] = dv[1] / np.sqrt(6)
    vals = p.moments(f, vmap, dv, constant(space, 5), constant(space, 2), 2)
    n = 4 * np.pi
    for k, target in [("M0", n), ("M1", n), ("M2par", 7 * n / 3), ("M2perp", 5 * n)]:
        assert_allclose(vals[k], constant(space, target), atol=1e-12)
    bm = p.average(vals["BiMaxwellianMoments"])
    for comp, target in zip(bm, (n, 1.0, 4 / 3, 2.5), strict=True):
        assert_allclose(comp, target)
    assert_allclose(p.average(f, 5), 1)
    with pytest.raises(ValueError):
        p.average(f[..., :32], 5)


def test_velocity_modes():
    # Independent quadrature, non-zero first and second v_parallel and first mu modes.
    rng = np.random.default_rng(5)
    a, b, c, d = rng.normal(size=(4, 12, 8))
    a += 5
    f = np.zeros((1, 1, 1, 12, 8, 48))
    f[0, 0, 0, :, :, [0, 4, 32, 5]] = np.stack([a, b, c, d]) * np.sqrt(8)
    vm = rng.normal(size=(12, 8, 4))
    vm[..., 2] += 7
    out = p.moments(f, vm, (1, 1), constant((1, 1, 1), 2.0), constant((1, 1, 1), 1.0), 2.0)
    q, w = np.polynomial.legendre.leggauss(4)
    integ = np.zeros(4)
    for x, wx in zip(q, w, strict=True):
        for y, wy in zip(q, w, strict=True):
            value = (
                a + np.sqrt(3) * x * b + np.sqrt(5) * 0.5 * (3 * x * x - 1) * c + np.sqrt(3) * y * d
            ) / 2
            v = (vm[..., 0] + np.sqrt(3) * x * vm[..., 1]) / np.sqrt(2)
            mu = (vm[..., 2] + np.sqrt(3) * y * vm[..., 3]) / np.sqrt(2)
            integ += np.pi * wx * wy / 4 * np.array([np.sum(value * t) for t in (1, v, v * v, 2 * mu)])
    for k, target in zip(("M0", "M1", "M2par", "M2perp"), integ, strict=True):
        assert_allclose(p.average(out[k]), target)


def test_core_and_signed_flux():
    shape = (2, 4, 3)
    fields = [
        np.concatenate(
            [constant(shape, v) for v in (2.0, 3.0, 5 * p.EV / mass, 7 * p.EV / mass)], axis=-1
        )
        for mass in p.MASS.values()
    ]
    y = np.broadcast_to(np.arange(4)[None, :, None], shape)
    phi = constant(shape, y * 3)
    core = p.core_fields(*fields, phi)
    assert_allclose(core[:, 0, 0, 0], [2, 2, 3, 3, 5, 5, 7, 7, 0])
    b = np.zeros((3, *shape))
    b[2] = 1
    field = 2.0 + y
    jac = np.ones(shape)
    flux = p.drift(core, b, field, jac, 1.0, 1.0)
    for species, sign in [("elc", 1), ("ion", -1)]:
        v = -3 / field + sign * 7 / field**2
        assert_allclose(flux[species + "_vr"], v)
        assert_allclose(flux[species + "_Gamma"], 2 * v)
        assert_allclose(flux[species + "_thermal"], 19 * p.EV * v)
