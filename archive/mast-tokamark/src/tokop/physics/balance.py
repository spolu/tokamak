"""Fixed-volume analytic Track B. Last axis: electron count, electron thermal energy (J)."""

import torch
from torch import nn

EV = 1.602176634e-19
DT = 0.005


def inventories(profile, volume):
    count = profile[..., 1] * volume
    return torch.stack((count, 1.5 * EV * count * profile[..., 0]), dim=-1)


def profiles(state, volume):
    count, energy = state.unbind(-1)
    return torch.stack((energy / (1.5 * EV * count), count / volume), dim=-1)


def advance(state, internal, source, outer, dt=DT):
    """Rates per face/cell in electrons/s, W. Reserve fixed sinks before limiting donor outflows."""
    available = state + dt * source
    available = torch.cat(
        (available[..., :-1, :], available[..., -1:, :] - dt * outer.unsqueeze(-2)), -2
    )
    if (available <= 0).any():
        raise ValueError("Prescribed sinks exhaust inventory; shorten the step")
    zero = torch.zeros_like(available[..., :1, :])
    outgoing = torch.cat((internal.relu(), zero), -2) + torch.cat((zero, (-internal).relu()), -2)
    fraction = (available * 0.99 / (dt * outgoing).clamp_min(1e-30)).clamp_max(1)
    limiter = torch.where(internal >= 0, fraction[..., :-1, :], fraction[..., 1:, :])
    faces = torch.cat((zero, limiter * internal, zero), -2)
    return available + dt * (faces[..., :-1, :] - faces[..., 1:, :]), (limiter < 1).sum()


def diffuse(state, volume, diffusivity):
    """Fick exchange of both inventory densities on equal-width analytic cells."""
    density = state / volume[..., None]
    return (density[..., :-1, :] - density[..., 1:, :]) * diffusivity


class PositiveDiffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_d = nn.Parameter(torch.zeros(2))

    def forward(self, state, volume):
        return diffuse(state, volume, self.log_d.exp())
