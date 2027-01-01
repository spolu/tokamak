"""CPU checks for one-step MSE plus the realizability penalty."""

import json

import numpy as np
import pytest
import torch

from forecast.e5_inputs import restore_scales
from forecast.model import AxialT, rollout_loss
from forecast.realizability import Realizability

MARGIN = 1e-4


def scales(mean=None, std=None):
    fields = {
        "mean": np.zeros(9) if mean is None else mean,
        "std": np.ones(9) if std is None else std,
        "constant": np.zeros(9, dtype=bool),
    }
    return restore_scales(
        {"markers": ["private"], "fields": fields, "geometry": fields, "controls": fields}
    )


def test_species_units_and_balanced_squared_hinges():
    # Dimensionless, moment-major pairs. Includes low/negative densities, a rank-one
    # matrix, invalid flow, negative parallel and perpendicular moments, and arbitrary phi.
    raw = np.array(
        [
            [1, 1, 3, 0, 1, 1, 2, -3, 100],
            [-1, 0, 0, 0, 2, 1, 1, 1, -3],
            [1, 1, 2, 0, 4, -4, 1, 1, 0],
            [1, 1, 0, 0, 1, 1, -5, 1, 1],
        ],
        dtype=float,
    )
    expected = sum((MARGIN + d) ** 2 for d in (2, 3, 1, 0, 0, 4, 5)) / 16
    mean = np.array([0.5, 1, -0.5, 0.25, 1, 0.5, 2, 1, 1])
    std = np.array([1, 1, 0.25, 0.5, 1, 1, 2, 0.5, 2])
    z = torch.tensor((raw - mean) / std).reshape(2, 2, 9, 1, 1).transpose(1, 2)
    # n=(1e19,2e18), v=(1e6,1e4). No raw SI products should enter FP32 arithmetic.
    units = np.array([1e19, 2e18, 1e25, 2e22, 1e31, 2e26, 1e31, 2e26, 10])
    for unit in (np.ones(9), units):
        objective = Realizability(scales(mean * unit, std * unit))
        value = objective.penalty(z)
        assert value.dtype == torch.float32
        assert value.item() == pytest.approx(expected)
        policy = objective.policy()
        assert policy == Realizability.policy() and "private" not in json.dumps(policy)
        assert policy["weight"] == 1.0 and policy["margin"] == MARGIN and policy["scaling"]


@pytest.mark.parametrize("weight", [-0.1, float("nan"), float("inf")])
def test_bad_weight(weight):
    with pytest.raises(ValueError, match="realizability weight"):
        Realizability(scales(), weight=weight)


@pytest.mark.parametrize("weight", [1.0, 0.1, 0.3])
def test_mse_all_fields_plus_eigenvalue_gradient(weight):
    # Electron matrix [[1,4],[4,7]] has eigenvalue -1 with eigenvector (2,-1)/sqrt(5).
    pred = torch.tensor([1, 1, 4, 0, 7, 1, 1, 1, 3.0]).view(1, 9, 1, 1, 1).requires_grad_()
    targets = torch.zeros_like(pred[:, None])
    objective = Realizability(scales(), weight=weight)
    expected = (1 + MARGIN) ** 2 / 4
    assert objective.penalty(pred.bfloat16()).item() == pytest.approx(expected)
    loss = objective(lambda h, g, c: pred, targets, None, None, targets)
    assert loss.item() == pytest.approx(pred.detach().square().mean().item() + weight * expected)
    loss.backward()
    correction = -(1 + MARGIN) / 10 * torch.tensor([4, 0, -4, 0, 1, 0, 0, 0, 0.0])
    torch.testing.assert_close(
        pred.grad.flatten(), 2 * pred.detach().flatten() / 9 + weight * correction
    )


def test_zero_repeated_eigenvalue_and_hinge_boundary_gradients():
    objective = Realizability(scales())
    zero = torch.zeros(1, 9, 1, 1, 1, requires_grad=True)
    loss = objective.penalty(zero)
    assert loss.item() == pytest.approx(MARGIN**2)
    loss.backward()
    expected = -MARGIN / 4 * torch.tensor([1, 1, 0, 0, 1, 1, 2, 2, 0.0])
    torch.testing.assert_close(zero.grad.flatten(), expected, atol=1e-10, rtol=1e-6)

    # Both matrices have minimum eigenvalue zero, opposite flow signs.
    x = torch.tensor([1, 1, 1, -1, 1, 1, MARGIN, MARGIN, 0.0]).view_as(zero).requires_grad_()
    objective.penalty(x).backward()
    expected = -MARGIN / 4 * torch.tensor([1, 1, -2, 2, 1, 1, 0, 0, 0.0])
    torch.testing.assert_close(x.grad.flatten(), expected, atol=1e-10, rtol=1e-6)

    for value in (MARGIN, 1.0):
        valid = torch.full_like(zero, value)
        valid[:, 2:4] = 0
        loss = objective.penalty(valid.requires_grad_())
        loss.backward()
        assert loss.item() == 0 and not valid.grad.count_nonzero()


@pytest.mark.parametrize("channel,bad", [(0, np.nan), (2, np.inf), (5, -np.inf), (7, np.inf)])
def test_nonfinite_moments_propagate(channel, bad):
    x = torch.ones(1, 9, 1, 1, 1)
    x[:, channel] = bad
    assert not torch.isfinite(Realizability(scales()).penalty(x))


def test_initial_loss_recomputation_and_bf16_parity():
    torch.manual_seed(17)
    grid = (4, 4, 4)
    model = AxialT(grid=grid, width=24, heads=3, depth=1, history=4)
    history = torch.randn(2, 4, 9, *grid)
    inputs = history, torch.randn(2, 11, *grid), torch.randn(2, 3)
    targets = torch.randn_like(history[:, :1])
    objective = Realizability(scales())
    mse = rollout_loss(model, *inputs, targets)
    penalty = objective.penalty(model(*inputs))
    assert 0 < penalty < mse

    def evaluate(*, bf16=False, recompute=False):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            loss = objective(model, *inputs, targets, recompute=recompute)
        assert loss.dtype == torch.float32
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        return loss.detach(), grad

    loss, grad = evaluate()
    torch.testing.assert_close(loss, mse + penalty)
    torch.testing.assert_close(evaluate(recompute=True), (loss, grad))
    mixed, mixed_grad = evaluate(bf16=True)
    torch.testing.assert_close(mixed, loss, rtol=0.01, atol=0)
    assert (mixed_grad - grad).norm() < 0.05 * grad.norm()


def test_one_step_and_shape_checks():
    objective = Realizability(scales())
    history = torch.ones(1, 4, 9, 1, 1, 1)
    for horizon in (0, 2):
        with pytest.raises(ValueError, match="H=1"):
            objective(None, history, None, None, history[:, :horizon])
    with pytest.raises(ValueError, match="Prediction shape"):
        objective(lambda h, g, c: h[:, 0, :8], history, None, None, history[:, :1])
    with pytest.raises(ValueError, match="prediction"):
        objective.penalty(history[:, 0, :8])
    with pytest.raises(ValueError, match="training scales"):
        Realizability(scales(std=np.zeros(9)))
