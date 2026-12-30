"""Frozen E5 diagnostics: separate the radial position, metric and eight-frame history.

The 2-cell permutation is confined to the open-field region. Swapping all three
inputs together is an equivariance check, not a physical counterfactual.
"""

import torch
from torch.func import functional_call


def swap(x, axis, other):
    if x.size(axis) != 36 or other not in (10, 12):
        raise ValueError("Expected adjacent SOL patch")
    perm = torch.arange(36, device=x.device).reshape(18, 2)
    perm[[11, other]] = perm[[other, 11]]
    return x.index_select(axis, perm.flatten())


def intervention(net, history, geo, ctrl, treatment, other=12):
    if (
        treatment not in ("base", "position", "history", "geometry", "joint", "midpoint")
        or net.training
    ):
        raise ValueError("Frozen probes only")
    if other not in (10, 12):
        raise ValueError("Only adjacent patches")
    if treatment in ("joint", "history"):
        history = swap(history, 2, other)
    if treatment in ("joint", "geometry"):
        geo = swap(geo, 1, other)
    if treatment in ("joint", "position", "midpoint"):
        px = net.position[0].detach().clone()
        if treatment == "midpoint":
            px[11] = (px[10] + px[12]) / 2
        else:
            px[[11, other]] = px[[other, 11]]
        return functional_call(net, {"position.0": px}, (history[None], geo[None], ctrl[None]))[0]
    return net(history[None], geo[None], ctrl[None])[0]


def bridge_potential(history):
    """Diagnostic once at the branch point. Preserve every fluctuation and moment."""
    result = history.clone()
    mean = history[:, 8].mean(dim=2, keepdim=True)
    for x in (22, 23):
        chord = ((24 - x) * mean[:, 21] + (x - 21) * mean[:, 24]) / 3
        result[:, 8, x] += chord - mean[:, x]
    return result


@torch.inference_mode()
def pulse(net, history, geo, ctrl, std, guard):
    """Central ±1 V on one radius in the last frame. No shift of the equilibrium."""
    for x in (22, 23):
        pair = []
        for sign in (-1, 1):
            h = history.clone()
            h[-1, 8, x] += sign / float(std[8])
            y = next(probe(net, h, geo, ctrl, "base", 1, guard))
            pair.append(y)
        delta = (pair[1].double() - pair[0].double()) / 2
        yield x, delta * torch.as_tensor(std, device=history.device)[:, None, None, None]


@torch.inference_mode()
def probe(net, history, geo, ctrl, treatment, steps, guard, other=12):
    if history.shape != (8, 9, 36, 24, 16) or not 1 <= steps <= 24:
        raise ValueError("Expected an eight-frame model history and a short local probe")
    for _ in range(steps):
        guard()
        y = intervention(net, history, geo, ctrl, treatment, other)
        if not torch.isfinite(y).all() or y.square().mean((1, 2, 3)).sqrt().max() > 100:
            raise ValueError("Unstable probe")
        yield y
        history = torch.cat((history[1:], y[None]))
