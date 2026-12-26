"""Scale-up objective and H=1 update. E3 pins the original model and MSE training sources."""

import math

import torch

from .data import FIELDS

NAME = "relative"
EPS = 1e-6


def relative_l2(prediction, target):
    """Fit C: one FP32 spatial norm ratio per standardized example and field."""
    if prediction.shape != target.shape or target.ndim != 5 or target.shape[1] != len(FIELDS):
        raise ValueError("Expected matching [batch,9,x,y,z] fields")
    y = target.float()
    error = prediction.float() - y
    num = torch.linalg.vector_norm(error, dim=(-3, -2, -1))
    den = torch.linalg.vector_norm(y, dim=(-3, -2, -1))
    return (num / (den + EPS)).mean()


def one_step(
    model, history, geometry, controls, targets, *, recompute=False, criterion=relative_l2
):
    if (
        recompute
        or history.ndim != 6
        or history.shape[1] not in (4, 8)
        or targets.shape != history[:, :1].shape
    ):
        raise ValueError(
            "Expected four or eight real/padded slots and one target without recomputation"
        )
    return criterion(model(history, geometry, controls), targets[:, 0])


def update(model, optimizer, batch, *, bf16=False, recompute=False):
    """Match training.update's optimizer and finite checks without rebinding its MSE loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=batch[0].device.type, dtype=torch.bfloat16, enabled=bf16):
        loss = one_step(model, *batch, recompute=recompute)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite rollout loss")
    loss.backward()
    norms = torch.stack([p.grad.norm() for p in model.parameters() if p.requires_grad])
    norm = torch.linalg.vector_norm(norms).item()
    if not math.isfinite(norm):
        raise FloatingPointError("Nonfinite gradients")
    optimizer.step()
    return loss.item(), norm
