"""Frozen FAFT probes: two phases of a four-cell radial wave, not a rollout fix."""

import torch

from stripe_probe import probe

BAND = slice(4, 12)


def wave(phase):
    """Two complete cycles, both zero-mean and unit RMS on the same eight cells."""
    if phase not in (0, 1):
        raise ValueError("Expected aligned or one-cell-shifted wave")
    return torch.tensor([1.0, 1.0, -1.0, -1.0] * 2).roll(phase)


def perturb(history, scale, phase, volts):
    if history.shape != (8, 9, 36, 24, 16) or not 0 < scale or abs(volts) != 1:
        raise ValueError("Expected model history and a one-volt pulse")
    h = history.clone()
    h[-1, 8, BAND] += wave(phase)[:, None, None] * (volts / scale)
    return h


def branches(history, reference):
    """Change only radial potential means, either within pairs or at pair centers.

    Reference and history are standardized. The two perturbations have equal
    RMS over the eight frames and eight cells; no forcing after initialization.
    """
    if history.shape != (8, 9, 36, 24, 16) or reference.shape != (8,):
        raise ValueError("Invalid history or radial reference")
    drift = reference.double() - history[:, 8, BAND].double().mean((2, 3))
    centers = drift.reshape(8, 4, 2).mean(2).repeat_interleave(2, 1)
    contrasts = drift - centers
    c, d = centers.norm(), contrasts.norm()
    if not 0 < d <= c:
        raise ValueError("Cannot match amplitudes by reducing the center shift")
    yield "original", history
    for label, delta in (("centers", centers * (d / c)), ("contrasts", contrasts)):
        h = history.clone()
        h[:, 8, BAND] += delta[:, :, None, None].to(h.dtype)
        yield label, h


@torch.inference_mode()
def response(net, history, geo, ctrl, std, guard, steps=6):
    """Return central differences. Perturb once, then use predicted histories only."""
    if not 1 <= steps <= 8:
        raise ValueError("Short probe only")
    for phase in (0, 1):
        branches = []
        for sign in (-1, 1):
            h = perturb(history, std[8], phase, sign)
            outputs = probe(net, h, geo, ctrl, "base", steps, guard)
            branches.append(torch.stack([y[[0, 1, 8]] for y in outputs]))
        delta = (branches[1].double() - branches[0].double()) / 2
        scale = torch.tensor([std[0] / 1e18, std[1] / 1e18, std[8]], dtype=torch.float64)
        yield phase, delta * scale[None, :, None, None, None]
