"""Retrospective validity: normalized Euclidean projection, not clipping or filtering."""

import numpy as np
import pytest

from grid_path import MODELS, STRIDES, correction, order, outputs, projection


def test_projection_cone_optimality():
    # Moreau decomposition: feasible point + orthogonal residual in polar cone.
    rng = np.random.default_rng(42)
    a, b, c = rng.normal(size=(3, 2048))
    for t in (0.0517, 0.26, 1, 2.4):
        x, y, z = projection(a, b, c, t)
        np.testing.assert_array_less(np.hypot(x - z, np.sqrt(2) * t * y), x + z + 1e-12)
        da, db, dc = a - x, b - y, c - z
        np.testing.assert_array_less(np.hypot(da - dc, np.sqrt(2) * db / t), -da - dc + 1e-10)
        np.testing.assert_allclose(x * da + y * db + z * dc, 0, atol=1e-11)
        np.testing.assert_allclose(projection(x, y, z, t), [x, y, z], atol=1e-12)


def test_full_state_no_mask_or_clipping():
    fields = np.zeros((2, 9, 3))
    fields[:, :2] = 2
    fields[:, 4:8] = 1
    fields[:, 8] = -100
    std = np.arange(1, 10, dtype=float)
    assert not correction(fields, std).any()
    fields[0, 6, 0] = -7
    fields[1, 6, 2] = -14
    fields[0, 1, 1] = -2
    prev = fields.copy()
    np.testing.assert_allclose(correction(fields, std), [0, 1, 0, 0, 0, 0, 5, 0, 0], atol=1e-12)
    np.testing.assert_array_equal(fields, prev)
    fields[:, 2] = 5
    assert correction(fields, std)[[0, 2, 4]].min() > 0
    fields[0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        correction(fields, std)


def test_interleaved_nonterminal_checkpoint_inventory():
    plan = order()
    assert len(plan) == 117
    assert len(set(outputs())) == 117 * 17
    for i, model in enumerate(MODELS):
        assert sorted(step for run, step in plan.values() if run == model) == list(
            range(STRIDES[i], 40 * STRIDES[i], STRIDES[i])
        )
    for rank in (0, 1):
        ids = list(plan.values())[rank::2]
        assert all(19 <= sum(name == k for name, _ in ids) <= 20 for k in MODELS)
