"""M-1. Equal-input direct forecasting with causal prefix reconstruction.

Inputs: standardized profile/sensor histories and actuator trace with NaNs at
unavailable samples, native increasing radii. There is deliberately no field,
target, shot identity, reconstruction validity or forecast mask argument.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from tokop.models.operator import interpolation

T, R, D, HEADS, GROUPS, MODES, SENSORS = 10, 120, 120, 5, 6, 12, 115
DH = D // HEADS
EPS = 1e-6


def linear(dim, out):
    return nn.Linear(dim, out, bias=False)


def gate(x, g):
    """Five sigmoid output gates from the pre-normalized token, shared across mixer types."""
    return (x.unflatten(-1, (HEADS, DH)) * g.sigmoid().unsqueeze(-1)).flatten(-2)


class Attention(nn.Module):
    """Attend only on one axis. Prefix-causal in time; bidirectional in radius."""

    def __init__(self, *, temporal):
        super().__init__()
        self.temporal = temporal
        self.length = T if temporal else R
        self.qkv = linear(D, 3 * D)
        self.qnorm = nn.RMSNorm(DH, eps=EPS)
        self.knorm = nn.RMSNorm(DH, eps=EPS)
        self.out = linear(D, D)
        freq = 10000.0 ** (-torch.arange(0, DH, 2, dtype=torch.float32) / DH)
        phase = torch.outer(torch.arange(self.length, dtype=torch.float32), freq)
        # 1 unit = one released 5 ms interval or one uniform radial grid cell.
        self.register_buffer("cos", phase.cos()[:, None, :], persistent=False)
        self.register_buffer("sin", phase.sin()[:, None, :], persistent=False)

    def rotate(self, x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * self.cos - b * self.sin, b * self.cos + a * self.sin), dim=-1)

    def forward(self, x, g):
        shape = x.shape
        q, k, v = self.qkv(x).reshape(-1, self.length, 3, HEADS, DH).unbind(2)
        q = self.rotate(self.qnorm(q)).transpose(1, 2)
        k = self.rotate(self.knorm(k)).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), is_causal=self.temporal)
        return self.out(gate(y.transpose(1, 2).reshape(shape), g))


class Stack(nn.Module):
    """A: a single ordered stack projection per prefix, without materializing ten copies."""

    def __init__(self):
        super().__init__()
        self.project = linear(T * D, 44)
        self.out = linear(44, D)

    def forward(self, x, g):
        # Summing slot contributions equals projecting a right-zero-padded concatenation.
        w = self.project.weight.view(44, T, D)
        y = torch.einsum("...td,otd->...to", x, w).cumsum(-2)
        return gate(self.out(F.gelu(y)), g)


class GatedHistory(nn.Module):
    """B: only the historical encoder carries a hidden state, reset for each window."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(D, 80, batch_first=True, bias=False)
        self.out = linear(80, D)

    def forward(self, x, g):
        y, _ = self.gru(x.reshape(-1, T, D))
        return gate(self.out(y).reshape(x.shape), g)


class Spectral(nn.Module):
    """Grouped low-mode channel mixing. Match stored Q/K/V/output matrix count."""

    def __init__(self):
        super().__init__()
        width = D // GROUPS
        self.weight = nn.Parameter(torch.randn(MODES, GROUPS, width, width, 2) / width**0.5)

    def forward(self, x, g):
        ext = F.pad(x.reshape(-1, R, D).transpose(1, 2), (8, 8), mode="reflect")
        f = torch.fft.rfft(ext, dim=-1)[..., :MODES].transpose(1, 2)
        y = torch.einsum(
            "bmgi,mgio->bmgo", f.unflatten(-1, (GROUPS, D // GROUPS)), torch.view_as_complex(self.weight)
        )
        mixed = torch.fft.irfft(y.flatten(2), n=R + 16, dim=1)[:, 8:-8]
        return gate(mixed.reshape(x.shape), g)


class SharedBlock(nn.Module):
    """Construct common weights before any arm-specific modules consume random draws."""

    def __init__(self):
        super().__init__()
        self.pre_time = nn.RMSNorm(D, eps=EPS)
        self.pre_space = nn.RMSNorm(D, eps=EPS)
        self.pre_ff = nn.RMSNorm(D, eps=EPS)
        self.time_gate = linear(D, HEADS)
        self.space_gate = linear(D, HEADS)
        self.pointwise = linear(D, D)
        self.up = linear(D, 320)
        self.down = linear(160, D)

    def forward(self, x, temporal, spatial):
        h = self.pre_time(x).transpose(1, 2)
        x = x + temporal(h, self.time_gate(h)).transpose(1, 2)
        h = self.pre_space(x)
        x = x + self.pointwise(h) + spatial(h, self.space_gate(h))
        u, v = self.up(self.pre_ff(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * v)


class Output(NamedTuple):
    forecast: torch.Tensor
    profiles: torch.Tensor
    sensors: torch.Tensor
    equilibrium: torch.Tensor


def history_features(history, native, grid):
    """Build age, masks and skip connection only from retained observations."""
    valid = torch.isfinite(history)
    clean = history.masked_fill(~valid, 0.0)
    time = torch.arange(T, device=history.device).view(1, T, 1, 1)
    last = torch.where(valid, time, -1).cummax(dim=1).values
    age = torch.where(last >= 0, time - last, T).to(history.dtype) / T
    anchor = clean.gather(1, last[:, -1:].clamp_min(0)).masked_fill(last[:, -1:] < 0, 0.0)
    values = torch.cat((clean, valid.to(clean.dtype), age), dim=-1)
    lifted = interpolation(native, grid)(values.transpose(1, 2).flatten(2))
    features = lifted.unflatten(-1, (T, 6)).transpose(1, 2)
    return torch.cat((features, grid[:, None, :, None].expand(-1, T, -1, -1)), dim=-1), anchor


def observe(x, project):
    return project(x.transpose(1, 2).flatten(2)).unflatten(-1, (T, 2)).transpose(1, 2)


class Maximal(nn.Module):
    def __init__(self, arm, contract):
        super().__init__()
        if arm not in ("A", "B", "C", "D") or contract not in ("P", "PF"):
            raise ValueError("Unknown M-1 configuration")
        self.contract = contract
        self.profile_in = linear(7, D)
        self.sensor_in = linear(2 * SENSORS, D)
        self.positions = nn.Parameter(0.02 * torch.randn(T, D))
        self.blocks = nn.ModuleList(SharedBlock() for _ in range(4))
        self.final = nn.RMSNorm(D, eps=EPS)
        self.recover = linear(D, 2)
        self.global_heads = linear(D, SENSORS + 259)
        self.actuator = linear(160, 16)
        self.leads = nn.Parameter(0.02 * torch.randn(T, 8))
        self.predict = nn.Sequential(linear(D + 32 + 8, 64), nn.SiLU(), linear(64, 2))
        # Independent streams keep Fourier initial weights matched across A/B/C too.
        spatial_seed = torch.randint(0, 2**31, (), device="cpu").item()
        self.temporal = nn.ModuleList(
            Stack() if arm == "A" else GatedHistory() if arm == "B" else Attention(temporal=True)
            for _ in self.blocks
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(spatial_seed)
            self.spatial = nn.ModuleList(
                Attention(temporal=False) if arm == "D" else Spectral() for _ in self.blocks
            )

    def context(self, trace, times, cut):
        """Mask availability as well as values. Segment zero = pre-cut; segments 1–10 = replay."""
        past = times < cut[:, None, None]
        slots = torch.arange(220, device=trace.device)[None, :, None]
        allowed = (slots < 20) & past
        if self.contract == "PF":
            allowed = allowed | ((slots >= 20) & ~past)
        valid = allowed & torch.isfinite(trace) & torch.isfinite(times)
        features = torch.cat((trace.masked_fill(~valid, 0.0), valid.to(trace.dtype)), dim=-1)
        enc = F.silu(self.actuator(features.reshape(-1, 11, 160)))
        denom = torch.arange(1, T + 1, device=enc.device, dtype=enc.dtype)
        prefix = enc[:, 1:].cumsum(1) / denom[None, :, None]
        return torch.cat(
            (enc[:, :1].expand(-1, T, -1), prefix, self.leads.expand(len(enc), -1, -1)), dim=-1
        )

    def forward(self, history, sensors, radii, trace, times, cut):
        native = (radii - radii[:, :1]) / (radii[:, -1:] - radii[:, :1])
        grid = torch.linspace(0, 1, R, device=radii.device, dtype=radii.dtype).expand_as(native)
        project = interpolation(grid, native)
        features, anchor = history_features(history, native, grid)
        valid = torch.isfinite(sensors)
        magnetic = self.sensor_in(
            torch.cat((sensors.masked_fill(~valid, 0.0), valid.to(sensors.dtype)), -1)
        )
        x = self.profile_in(features) + (magnetic + self.positions)[:, :, None]
        for block, temporal, spatial in zip(self.blocks, self.temporal, self.spatial, strict=True):
            x = block(x, temporal, spatial)
        z = self.final(x)
        profiles = observe(self.recover(z), project)
        measurements, field = self.global_heads(z.mean(2)).split((SENSORS, 259), dim=-1)
        control = self.context(trace, times, cut)
        state = z[:, -1:].expand(-1, T, -1, -1)
        query = control[:, :, None].expand(-1, -1, R, -1)
        delta = self.predict(torch.cat((state, query), dim=-1))
        return Output(anchor + observe(delta, project), profiles, measurements, field)
