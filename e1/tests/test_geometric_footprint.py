"""Averaging a thermal ratio is distinct from reconstructing it at mean momentum."""

import numpy as np

from gyrofluid.geometric import footprint, interval, mixed, support, thirds


def test_invalid_density_planes_are_counted():
    u = np.tile([1.0, 0.0, 1.5, 1.0, 0.0, 0.0], (24, 8, 1))
    w = np.ones((24, 8))
    u[:, 0, 0] = 0.0
    assert thirds.certificate(u, w)["gram_invalid_other"] == 24
    assert interval.refine_undecided(u, w)["interval_witness"] == 24
    u[:, 2, 0] = 0.0
    assert footprint.summary(u[:, 0])["Tpar_eV"] is None
    assert support.local(u, w, 0)["point_eV"] is None
    assert thirds.certificate(u, w)["gram_invalid_other"] == 48
    assert interval.refine_undecided(u, w)["interval_witness"] == 0


def test_interval_matches_explicit_witness():
    raw = np.tile([1.0, 0.0, 1.5, 1.0, 0.0, 0.0], (5, 4, 1))
    raw[1, :, 4] = 4.0
    raw[2, :, 5] = 2.0
    # Uniform T=1 fails at the first corner, but +0.25 mixed works.
    raw[3, 0, 5] = 1.1
    # Must retain |thirds| and marginals even in the infeasible case.
    raw[4, 0:2, 5] = 1.1
    w = np.ones((5, 4))
    assert not thirds.assess(raw, w)[1][3]
    assert interval.refine(raw, w, depth=1)[3] == 0
    np.testing.assert_array_equal(interval.refine(raw, w), [1, -1, -1, 1, -1])


def test_gram_bounds():
    raw = np.tile([1.0, 0.0, 1.5, 1.0, 0.0, 0.0], (3, 4, 1))
    raw[1, :, 4] = 4.0
    raw[2, :, 5] = 2.0
    impossible, witness, _, _ = thirds.assess(raw, np.ones((3, 4)))
    np.testing.assert_array_equal(impossible, [False, True, True])
    np.testing.assert_array_equal(witness, [True, False, False])
    raw[0, 0, 2] = 0.9
    assert thirds.assess(raw, np.ones((3, 4)))[1][0]


def test_feasible_state_never_ruled_out():
    rng = np.random.default_rng(69232)
    n, h, t, w = rng.uniform(0.01, 2.0, (4, 200, 4))
    u = rng.normal(size=n.shape)
    alpha, beta = rng.uniform(-0.75, 0.75, (2, 200, 4))
    raw = np.stack(
        (
            n,
            n * u,
            n * (0.5 * (t + u * u) + h),
            n * h,
            n * (alpha * t**1.5 + 3 * u * t + u**3),
            n * h * (beta * np.sqrt(t) + u),
        ),
        axis=-1,
    )
    assert not thirds.assess(raw, w)[0].any()
    assert np.all(interval.refine(raw, w) == 1)


def test_feasible_does_not_imply_zero_mixed():
    # q=(-1,2,2,20) needs t in (1,2); zero mixed would need -15/4.
    u = np.tile([1.0, 0.0, 1.0, 1.0], (24, 8, 1))
    w = np.tile([1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0], (24, 1))
    u[..., 2] += np.array([-1.0, 2.0, -1.0, 2.0, 2.0, 20.0, 2.0, 20.0]) / w
    a = mixed.certificate(u, w)
    assert a["feasible"] == a["planes"] == a["invalid_pressure"] == 48
    assert a["zero_mixed_positive"] == 0
    np.testing.assert_allclose(a["max_fraction"], 2 / 23)
    u[:, 0, 2] = -1.0
    a = mixed.certificate(u, w)
    assert a["feasible"] == 24


def test_full_support_needed():
    u = np.tile([1.0, 0.0, 2.0, 1.0], (1, 8, 1))
    u[0, 0, 2] = 0.75
    u[0, 2, 0] = 0
    a = mixed.certificate(u, np.ones((1, 8)))
    assert a["invalid_other"] == 1
    assert a["feasible"] == a["invalid_pressure"] == a["zero_mixed_positive"] == 1
    u[0, 0, 2] = 0
    a = mixed.certificate(u, np.ones((1, 8)))
    assert a["feasible"] == 0 and a["max_fraction"] is None


def test_thermal_marginal_is_stronger_than_mean_positivity():
    u = np.tile([1.0, 2.0, 2.0, 1.0], (1, 8, 1))
    u[:, 4:, 1] = -2.0
    a = mixed.certificate(u, np.ones((1, 8)))
    assert a["invalid_pressure"] == 2 and a["feasible"] == 0
    assert not footprint.condition(u.mean(axis=(0, 1)))


def test_local_z_contrast():
    a = np.tile([1.0, 0.0, 2.0, 1.0], (24, 8, 1))
    a[:, 4:, 2] = 0.75
    w = np.ones((24, 8))
    w[:, 4:] = 2.0
    r = support.local(a, w, 4)
    assert r["point_eV"] == r["avg_x_eV"] == -50
    assert r["other_z_eV"] == 200
    np.testing.assert_allclose(r["avg_z_eV"], 100 / 3)
    assert r["n_bad_cells"] == r["n_bad_weighted_cells"] == r["bad_z_pairs"] == 0
    assert r["bad_x_pairs"] == 48


def test_background_failure():
    v = np.tile([1.0, 0.5, 0.9, 1.0], (24, 1))
    row = footprint.summary(v)
    assert row["nonphysical"] == 24 and row["bad_mean"]
    np.testing.assert_allclose(row["Tpar_eV"], -45.0)


def test_one_phase_fails():
    a = np.tile([1.0, 0.5, 2.0, 1.0], (2, 1, 1, 24, 8, 1))
    a[0, 0, 0, 0, 4, 2] = 0.75
    row = footprint.ring_values(a, 0, 0, 4, 0)
    assert row["nonphysical"] == row["both_nonphysical"] == 1
    assert row["both_points"] == 48 and not row["bad_mean"]
    assert row["both_Tpar_eV"] > row["Tpar_eV"] > 0


def test_average_before_temperature():
    a = np.tile([1.0, 2.0, 2.0, 1.0], (2, 1, 1, 24, 8, 1))
    a[0, 0, 0, :, 6, 1] = -2.0
    row = footprint.ring_values(a, 0, 0, 4, 0)
    assert row["bad_mean"] and not row["both_bad_mean"]
    assert row["both_nonphysical"] == 48 and row["both_Tpar_eV"] == 200.0
