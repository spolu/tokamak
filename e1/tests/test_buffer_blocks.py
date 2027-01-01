"""Charge feasibility is local to the prescribed blocks, not just to the mean."""

import numpy as np
import pytest

from gyrofluid.buffer import blocks
from gyrofluid.geometric.reference import HATS


@pytest.mark.parametrize("axis", [1, 2, 4])
def test_bad_layer_needs_that_direction(axis):
    j = np.ones((2, 8))
    a = np.tile([1.0, 0.0, 3.0, 1.0], (2, 2, 8, 1))
    a[0, 0, (np.arange(8) & axis) == 0, 2] = 0.75
    a[1, 0, (np.arange(8) & axis) == 0, 0] = -0.1
    for mask in range(1, 8):
        s = blocks.certificate(HATS @ a, j, mask)
        assert s["valid"] == 0
        assert s["witnesses"] == 2 * bool(axis & mask)
        assert s["energy_only_possible"] == int(bool(axis & mask))
        assert s["infeasible"] == s["common_failed"] + int(not (axis & mask))
        assert s["cells"] == 2


def test_common_mass_only():
    j = np.ones((1, 8))
    a = np.tile([1.0, 0.1, 3.0, 1.0], (1, 2, 8, 1))
    a[0, 0, ::2, 0] = -0.1
    a[0, 1, 1::2, 0] = -0.1
    for mask in (1, 5, 7):
        row = blocks.certificate(HATS @ a, j, mask)
        assert row["total_failed"] == 0 and row["common_failed"] == row["infeasible"] == 1
