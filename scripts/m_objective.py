"""M-1 deterministic input eviction and losses. No supervision enters model.forward."""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from m_model import SENSORS, Output, R, T
from torch import nn

FAMILIES = (15, 40, 18, 18, 12, 10, 1, 1)


class Masks(NamedTuple):
    profiles: torch.Tensor
    sensors: torch.Tensor

    def take(self, index):
        return Masks(self.profiles[index], self.sensors[index])

    def hide(self, profiles, sensors):
        return profiles.masked_fill(self.profiles, float("nan")), sensors.masked_fill(
            self.sensors, float("nan")
        )


def evictions(n, seed, epoch, device):
    """Fixed archive order, independent of model RNG, batch order and microbatching.

    Training uses 1-based epochs. Epoch 0 is reserved for the fixed corruption panel.
    Pair profile values at a channel; masks do not depend on natural availability.
    """
    if n < 1 or not 0 <= epoch <= 50:
        raise ValueError("Invalid mask panel")
    g = torch.Generator(device=device).manual_seed(1_000_000 + 100 * seed + epoch)
    family = torch.repeat_interleave(torch.arange(len(FAMILIES)), torch.tensor(FAMILIES)).to(device)
    radius = torch.arange(R, device=device)
    time = torch.arange(T, device=device)[None, :, None]
    p = torch.empty(n, T, R, dtype=torch.bool, device=device)
    s = torch.empty(n, T, SENSORS, dtype=torch.bool, device=device)
    for start in range(0, n, 2048):
        b = min(n - start, 2048)
        draws = torch.rand((b, 1, 6), device=device, generator=g)
        mode, choice, width, offset, group, frame = draws.split(1, dim=-1)
        # 1/2 clean; 1/6 individual points; 1/6 band or sensor group; 1/6 whole frame.
        points = (mode >= 0.5) & (mode < 2 / 3)
        block = (mode >= 2 / 3) & (mode < 5 / 6)
        drop_frame = (mode >= 5 / 6) & (time == (frame * T).long())
        size = 12 + (13 * width).long()
        left = ((R - size + 1) * offset).long()
        band = block & (choice < 0.5) & (radius >= left) & (radius < left + size)
        group_mask = block & (choice >= 0.5) & (family == (group * len(FAMILIES)).long())
        random = torch.rand((b, T, R + SENSORS), device=device, generator=g) < 0.25
        p[start : start + b] = drop_frame | band | (points & random[:, :, :R])
        s[start : start + b] = drop_frame | group_mask | (points & random[:, :, R:])
    return Masks(p.unsqueeze(-1), s)


class Targets(NamedTuple):
    forecast: torch.Tensor  # standardized, native [B,10,120,2]
    profiles: torch.Tensor  # uncorrupted historical values
    sensors: torch.Tensor
    field: torch.Tensor  # true axis-referenced Wb/rad, [B,10,Z,R]; missing frames all NaN
    geometry: torch.Tensor  # axis R,Z and signed flux span, native units
    contour: (
        torch.Tensor
    )  # [B,10,K,2] fixed number of true LCFS landmarks in sampling coordinates [-1,1]

    def take(self, index):
        return Targets(*(x[index] for x in self))


class Parts(NamedTuple):
    forecast: torch.Tensor
    evicted: torch.Tensor
    equilibrium: torch.Tensor

    def total(self):
        return self.forecast + 0.25 * self.evicted + 0.25 * self.equilibrium


def counts(target, masks):
    """Compute denominators on the full effective batch for correctly weighted accumulation."""
    forecast = torch.isfinite(target.forecast).sum((0, 2))
    p = (torch.isfinite(target.profiles) & masks.profiles).sum((0, 1, 2))
    s = (torch.isfinite(target.sensors) & masks.sensors).sum((0, 1))
    by_group = torch.stack([x.sum() for x in s.split(FAMILIES)])
    return Parts(forecast, torch.cat((p, by_group)), torch.isfinite(target.geometry[..., 2]).sum())


def supported_mean(sums, counts):
    return (sums / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


def errors(pred, label, evicted=None):
    valid = torch.isfinite(label)
    if evicted is not None:
        valid = valid & evicted
    return (pred - label.masked_fill(~valid, 0)).masked_fill(~valid, 0).square()


def reconstruction(pred, target, masks, denom):
    p = errors(pred.profiles, target.profiles, masks.profiles).sum((0, 1, 2))
    s = errors(pred.sensors, target.sensors, masks.sensors).sum((0, 1))
    by_group = torch.stack([x.sum() for x in s.split(FAMILIES)])
    return supported_mean(torch.cat((p, by_group)), denom)


class Objective(nn.Module):
    """Decode fixed SVD coefficients only on the supervision side of the network.

    The stored full map stays the target (including the finite projection residual).
    Normalize coefficient/landmark outputs with training statistics. Scalar field and
    directional gradient scales are training standard deviations in physical units.
    """

    def __init__(self, basis, mean, std, field_scales, spacing):
        super().__init__()
        basis, mean, std, field_scales, spacing = (
            torch.as_tensor(x, dtype=torch.float32) for x in (basis, mean, std, field_scales, spacing)
        )
        if (
            basis.shape != (256, 65 * 65)
            or mean.shape != (259,)
            or std.shape != (259,)
            or field_scales.shape != (3,)
            or spacing.shape != (2,)
            or not all(torch.isfinite(x).all() for x in (basis, mean, std, field_scales, spacing))
            or not all((x > 0).all() for x in (std, field_scales, spacing))
        ):
            raise ValueError("Bad equilibrium normalizers")
        for key, x in (
            ("basis", basis),
            ("mean", mean),
            ("std", std),
            ("scales", field_scales),
            ("spacing", spacing),
        ):
            self.register_buffer(key, x)

    def decode(self, state):
        physical = state * self.std + self.mean
        field = (physical[..., :256] @ self.basis).unflatten(-1, (65, 65))
        return field, physical[..., 256:]

    def equilibrium(self, state, target, denom):
        field, geom = self.decode(state)
        good = torch.isfinite(target.geometry[..., 2])
        field_error = field - torch.nan_to_num(target.field)
        rms = (field_error / self.scales[0]).square().mean((-1, -2))
        dz, dr = torch.gradient(field_error, dim=(-2, -1))
        grad = (
            (dz / (self.spacing[0] * self.scales[1])).square()
            + (dr / (self.spacing[1] * self.scales[2])).square()
        ).mean((-1, -2)) * 0.5
        params = ((geom - torch.nan_to_num(target.geometry)) / self.std[-3:]).square()
        # Landmarks only enter this loss, never the predicted contour or conditional forecast.
        coords = torch.nan_to_num(target.contour).flatten(0, 1).unsqueeze(1)
        sampled = F.grid_sample(field.flatten(0, 1)[:, None], coords, align_corners=True)
        sampled = sampled.reshape(*good.shape, -1)
        edge = ((sampled - geom[..., 2:]) / self.std[-1]).square().mean(-1)
        landmarks = (params.sum(-1) + edge) / 4
        value = 0.5 * rms + 0.25 * grad + 0.25 * landmarks
        return value.masked_fill(~good, 0.0).sum() / denom.clamp_min(1)

    def forward(self, pred: Output, target: Targets, masks: Masks, denom: Parts):
        lead = errors(pred.forecast, target.forecast).sum((0, 2))
        return Parts(
            supported_mean(lead, denom.forecast),
            reconstruction(pred, target, masks, denom.evicted),
            self.equilibrium(pred.equilibrium, target, denom.equilibrium),
        )
