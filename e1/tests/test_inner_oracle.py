"""Synthetic radial-line checks, independent of production kernels."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from gyrofluid.inner.oracle import project

# Build interpolation from bit signs, not the oracle's tensor matrices.
_SIGNS = 2 * ((np.arange(8)[:, None] >> np.arange(3)) & 1) - 1
_PRODUCTS = _SIGNS[:, None, :] * _SIGNS[None, :, :]
_TO_VERTEX = ((1 + np.sqrt(3) * _PRODUCTS) / 2).prod(axis=2)
_TO_GAUSS = ((1 + _PRODUCTS / np.sqrt(3)) / 2).prod(axis=2)
_SLOPE = 0.18 * _SIGNS[:, 0] - 0.13 * _SIGNS[:, 2]
_J = 1 + _SLOPE / np.sqrt(3)
_W = 1 + _SLOPE / 3  # E^{-T} J for this linear field.


def _cell():
    return np.tile(np.array([[1.0, 0.0, 3.0, 1.0], [1.5, 0.5, 4.0, 1.0]])[:, None], (1, 8, 1))


def _positive(u):
    n, m, h, p = u.transpose(2, 0, 1)
    return (n > 0).all() and (p > 0).all() and (h - p - 0.5 * m**2 / n > 0).all()


class TestInnerOracle(unittest.TestCase):
    def checked(self, cell, vertices=True):
        raw = _TO_GAUSS @ cell if vertices else cell
        saved = raw.copy()
        out = project(raw, _J, vertices=vertices)
        assert_array_equal(raw, saved)
        self.assertTrue(_positive(out))
        projected = _TO_VERTEX @ out if vertices else out
        self.assertTrue(_positive(projected))
        assert_allclose(
            projected[1, :, 0] - projected[0, :, 0],
            cell[1, :, 0] - cell[0, :, 0],
            atol=2e-13,
            rtol=0,
        )
        weights = _W if vertices else _J
        for i in range(0, 8, 2):
            s = slice(i, i + 2)
            assert_allclose(
                weights[s] @ projected[:, s], weights[s] @ cell[:, s], atol=2e-13, rtol=0
            )
        return projected, out

    def test_identity(self):
        raw = _cell() + np.arange(64).reshape(2, 8, 4) / 500
        for vertices in (False, True):
            assert_array_equal(project(raw, _J, vertices=vertices), raw)

    def test_density_changes_both_species_only_on_bad_line(self):
        cell = _cell()
        cell[0, 2:4, 0] = [-0.2, 1.2]
        cell[1, 2:4, 0] = [1.5, 1.0]
        projected, out = self.checked(cell)
        mean = np.average([-0.2, 1.0], weights=_W[2:4])
        b = mean / (mean + 0.2)
        shift = (1 - b * (1 - 0.01 * (1 - b))) * (mean - np.array([-0.2, 1.0]))
        expected = cell.copy()
        expected[:, 2:4, 0] += shift
        assert_allclose(projected, expected, atol=2e-13, rtol=0)
        assert_array_equal(out[..., 1:], (_TO_GAUSS @ cell)[..., 1:])

    def test_density_repair_rechecks_both_species(self):
        cell = _cell()
        cell[0, :2, 0] = [-0.2, 1.2]
        cell[0, 0, 1] = 0.2  # Tiny repaired n makes the kinetic reserve negative.
        cell[1, 1, :2] = [1.0, 2.3]  # Removing density here requires H-only repair.
        projected, out = self.checked(cell)
        self.assertLess(projected[0, 0, 1], 0.2)
        self.assertGreater(projected[1, 1, 2], 4.0)
        raw = _TO_GAUSS @ cell
        assert_array_equal(out[1, :, [1, 3]], raw[1, :, [1, 3]])

    def test_h_only_preserves_momentum_and_pressure(self):
        cell = _cell()
        cell[1, 4:6] = [[2.0, 2.0, 0.0, 1.0], [1.0, -1.0, 5.0, 0.5]]
        for vertices, w in ((False, _J), (True, _W)):
            projected, out = self.checked(cell, vertices)
            raw = _TO_GAUSS @ cell if vertices else cell
            assert_array_equal(out[0], raw[0])
            assert_array_equal(out[..., [0, 1, 3]], raw[..., [0, 1, 3]])
            reserve = -2 * w[4] + 4 * w[5]
            q0 = 2 * reserve / (2 * w[4] + w[5])
            b = q0 / (q0 + 2)
            expected = 2 + q0 - b * (1 - 0.01 * (1 - b)) * (q0 + 2)
            self.assertAlmostEqual(projected[1, 4, 2], expected, delta=2e-13)

    def test_joint_kinetic_limit(self):
        cell = _cell()
        cell[0, 6:8, 1] = [-3.0, 3.0]  # Negative reserve, admissible totals.
        projected, _ = self.checked(cell)
        mean = np.average([-3.0, 3.0], weights=_W[6:8])
        b = (2 - mean) / (3 - mean)
        expected = mean + b * (1 - 0.01 * (1 - b)) * (np.array([-3.0, 3.0]) - mean)
        assert_allclose(projected[0, 6:8, 1], expected, atol=2e-13, rtol=0)

    def test_joint_pressure_limit(self):
        cell = _cell()
        cell[0, :2] = [[1.0, 0.0, 2.0, -0.5], [2.0, 1.0, 4.0, 1.0]]
        projected, _ = self.checked(cell)
        ratios = (_W[:2] @ cell[0, :2]) / (_W[:2] @ cell[0, :2, 0])
        b = ratios[3] / (ratios[3] + 0.5)
        expected = ratios + b * (1 - 0.01 * (1 - b)) * (cell[0, 0] - ratios)
        assert_allclose(projected[0, 0], expected, atol=2e-13, rtol=0)

    def test_zero_endpoint_requires_strict_backoff(self):
        for h, p in ((2.0, 0.0), (1.0, 1.0)):
            cell = _cell()
            cell[0, 1, 2:] = [h, p]
            self.checked(cell, vertices=False)

    def test_no_charge_preserving_density(self):
        cell = _cell()
        cell[:, :2, 0] = [[-0.1, 1.0], [1.0, -0.1]]
        raw = _TO_GAUSS @ cell
        self.assertTrue((raw[..., 0] > 0).all())
        with self.assertRaises(ValueError):
            project(raw, _J)

    def test_infeasible_totals(self):
        for m, h, p in ((0.0, 2.0, -1.0), (3.0, 4.0, 1.0), (0.0, -1.0, 1.0)):
            cell = _cell()
            cell[1, 4:6, 1:] = [m, h, p]
            with self.assertRaises(ValueError):
                project(_TO_GAUSS @ cell, _J)

    def test_reject_bad_gauss_inputs(self):
        for field, value in ((0, 0.0), (0, -0.01), (0, np.inf), (2, np.nan)):
            raw = _cell()
            raw[0, 3, field] = value
            for vertices in (False, True):
                with self.assertRaises(ValueError):
                    project(raw, _J, vertices=vertices)

    def test_reject_bad_weights(self):
        for value in (0.0, -1.0, np.nan):
            with self.assertRaises(ValueError):
                project(_cell(), np.tile([value, 1.0], 4))
        with self.assertRaises(ValueError):
            project(_cell(), np.arange(1.0, 9.0))
