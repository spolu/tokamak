"""Synthetic one-cell witnesses, obstructions and independent Gram checks."""

import numpy as np
import pytest

from gyrofluid.positive import oracle

J = np.array([1.0, 3.0, 1.0, 3.0, 2.0, 4.0, 2.0, 4.0])


def uniform():
    return np.tile([1.0, 0.0, 1.5, 1.0], (8, 1))


def test_tensor_extrapolation_and_primitive_screen():
    x, y, z = 2 * ((np.arange(8) >> np.arange(3)[:, None]) & 1) - 1
    u = uniform()
    u[:, 1] = x / np.sqrt(3)
    u[:, 2] += y * z / 3
    u[:, 3] += x * y * z / np.sqrt(27)
    v = oracle.vertices(u)
    np.testing.assert_allclose(v[:, 1], x)
    np.testing.assert_allclose(v[:, 2], 1.5 + y * z)
    np.testing.assert_allclose(v[:, 3], 1 + x * y * z, atol=1e-14)
    np.testing.assert_allclose(oracle.primitive(v)[:, 2], 2 * y * z * (1 - x), atol=1e-14)
    assert oracle.positive(uniform()).all()
    u[0, 0] = 0
    assert not oracle.positive(u)[0]


@pytest.mark.parametrize("gauss", [False, True])
@pytest.mark.parametrize("weight", [1e-12, 1.0, 1e12])
def test_known_optimum_preserves_both_marginals(gauss, weight):
    j = J * weight
    u = np.column_stack((uniform(), np.full((8, 2), 5.0)))
    if gauss:
        u[::2, :4] *= 0.1  # left vertex n < 0; Gauss T stays one
    original = u.copy()
    # Both branches require a nonzero transfer, with opposite signs.
    u[:, 2] += np.array([1, -1, -2, 2, -1, 1, 2, -2]) / J
    before = u.copy()
    r = oracle.solve(u, j)
    assert r.domain == ("gauss" if gauss else "vertices")
    assert r.feasible and r.residual < 1e-12
    np.testing.assert_allclose(r.margin, 1)
    np.testing.assert_allclose(r.t / weight, [-1, 2])
    after = oracle.correct(u, j, r.t)
    np.testing.assert_array_equal(u, before)
    np.testing.assert_allclose(after, original)
    np.testing.assert_array_equal(after[:, [0, 1, 3, 4, 5]], u[:, [0, 1, 3, 4, 5]])
    change = (j * (after[:, 2] - u[:, 2])).reshape(2, 2, 2) / weight
    for axis in (0, 2):
        np.testing.assert_allclose(change.sum(axis=axis), 0, atol=1e-14)
    assert oracle.positive(after).all()
    assert not (oracle.ellipse(after) <= 1).any()  # pressure LP does not enforce Gram


def test_gauss_positive_but_velocity_makes_vertex_infeasible():
    u = uniform()
    u[:, 1] = np.tile([1, -1], 4)
    u[:, 2] = 2
    assert oracle.positive(u).all()
    r = oracle.solve(u, J)
    assert r.domain == "vertices" and r.feasible is False
    np.testing.assert_allclose(r.margin, -1)


def test_gauss_fallback_still_requires_each_plane():
    u = uniform()
    u[::2] *= 0.1
    u[[2, 3], 2] = 0  # one negative x marginal at y=1
    r = oracle.solve(u, J)
    assert r.domain == "gauss" and r.feasible is False and r.margin < 0
    u[0, 0] = 0
    r = oracle.solve(u, J)
    assert r.feasible is False and r.t is None


def test_bad_vertex_pressure_does_not_trigger_fallback():
    u = uniform()
    u[::2, 3] = 0.1
    assert oracle.positive(u).all()
    r = oracle.solve(u, J)
    assert r.domain == "vertices" and r.feasible is False and r.t is None


def test_zero_margin_is_not_a_strict_witness():
    u = uniform()
    u[:, 2] = u[:, 3]
    r = oracle.solve(u, J)
    assert r.feasible is None and abs(r.margin) < 1e-14
    assert r.residual < 1e-12


def test_invalid_inputs():
    with pytest.raises(ValueError, match="y-independent"):
        oracle.solve(uniform(), np.arange(1, 9))
    with pytest.raises(ValueError, match="positive"):
        oracle.solve(uniform(), -J)
    with pytest.raises(ValueError, match="finite"):
        oracle.solve(uniform() * np.nan, J)
    with pytest.raises(ValueError, match="six-moment"):
        oracle.ellipse(uniform())


def test_raw_ellipse_matches_standardized_gram_eigenvalues():
    rng = np.random.default_rng(312)
    n, t, h = rng.uniform(0.2, 3, (3, 128))
    v, a, b = rng.normal(size=(3, len(n)))
    raw = np.column_stack(
        (
            n,
            n * v,
            n * (h + 0.5 * (v**2 + t)),
            n * h,
            n * (v**3 + 3 * v * t + a * t**1.5),
            n * h * (v + b * np.sqrt(t)),
        )
    )
    # Gram(1,X,X²,W), with the model's fourth moments, and Gram_W(1,X).
    gram = np.array(
        [
            [[1, 0, 1, 1], [0, 1, x, y], [1, x, 3, 1], [1, y, 1, 2]]
            for x, y in zip(a, b, strict=True)
        ]
    )
    psd = (np.linalg.eigvalsh(gram)[:, 0] >= 0) & (abs(b) <= 1)
    np.testing.assert_array_equal(oracle.ellipse(raw) <= 1, psd)
    np.testing.assert_allclose(oracle.ellipse(raw), a**2 / 2 + b**2, atol=1e-13)


def test_ellipse_boundary_and_invalid_primitives():
    u = np.column_stack((uniform(), np.zeros(8), np.ones(8)))
    u[1, 5] = -1
    u[2, 0] = u[3, 3] = 0
    u[4, 2] = 1
    u[5, 4] = np.nan
    np.testing.assert_array_equal(oracle.ellipse(u), [1, 1, np.inf, np.inf, np.inf, np.inf, 1, 1])
