import numpy as np
import pytest
from numpy.testing import assert_allclose

from e0 import noise_clock as nc
from e0 import omega


def trace(first, retries=2):
    return f"""E0 step 1 t={first} dt={first}
E0 step 25 t=0.25 dt=0.01
E0 reached target 551 26 0.26
Number of update calls 26
Number of forward-Euler calls 83
Number of RK stage-2 failures {retries}
Number of RK stage-3 failures 1
"""


def test_sparse_clock_and_stage_three_is_not_counted_twice():
    args = (26, 550, (0.0, 0.26))
    a = nc.clock(trace(0.01), *args)
    b = nc.clock(trace(0.02), *args)
    result = nc.compare_clocks(a, b)
    assert result["count_difference"] == 0
    assert result["samples"] == 2 and result["identical_dt"] == 1
    assert result["clock_max_ns"] == 1e7
    assert a["retries_stage2_only"] == a["retries_stage3"] == 1
    for bad in (
        trace(0.01, retries=3),
        trace(0.01).replace("step 25", "step 23"),
        trace(0.01).replace("26 0.26", "26 0.27"),
        trace(0.01).replace("dt=0.01", "dt=-0.01"),
    ):
        with pytest.raises(ValueError):
            nc.clock(bad, *args)


def test_binormal_projection_and_nonorthogonal_span():
    x = np.zeros((2, 4, 3, 8))
    x[..., 0] = np.array([0, 2, 0, 2])[None, :, None]
    x[..., 2] = 100  # y slope integrates to zero
    x[..., 5] = 4  # xz survives
    assert_allclose(nc.y_zero(x)[0, 0] * np.sqrt(8), [1, 0, 0, 4])
    assert nc.zero_share(x) == 0.5
    span = np.array([[1.0, 0, 0], [1, 1, 0]])
    assert_allclose(omega.projected_fraction(np.eye(3), span), 2 / 3)
    with pytest.raises(ValueError, match="Degenerate"):
        omega.projected_fraction(np.eye(3), np.ones((2, 3)))


def slab():
    ones = np.ones((36, 24, 16))
    geo = {"x": np.linspace(0, 0.12, 37), "z": np.linspace(-np.pi, np.pi, 17)}
    geo.update(jacobgeo=ones, bmag=ones, cmag=ones, gij=ones[None])
    return geo, np.full((36, 16), 2e19)


def test_generalized_modes_satisfy_rayleigh_identity_and_density_scaling():
    geo, density = slab()
    freq, shapes, factor = omega.modes(geo, density)
    assert np.all(np.diff(freq) <= 0)
    denser, _, _ = omega.modes(geo, 4 * density)
    assert_allclose(denser, 2 * freq, rtol=1e-10)
    radial, _, _ = omega.weights(geo, density)
    for i, shape in enumerate(shapes):
        phi = np.zeros((*geo["jacobgeo"].shape, 8))
        phi[..., [0, 1, 3, 5]] = shape[:, None] * np.sqrt(8)
        current = np.zeros_like(phi)
        current[..., 0] = (factor * shape[..., 2])[:, None]
        probe = nc.shape_probe(phi, current, density, geo)
        assert_allclose(probe["omega_rad_s"], freq[i], rtol=1e-10)
        assert_allclose(probe["current_gradient_cosine"], 1)
        assert_allclose(omega.radial_overlap(shape, shapes, radial), 1)
    density[0, 0] = 0
    with pytest.raises(ValueError, match="density"):
        omega.modes(geo, density)
