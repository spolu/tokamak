"""TCV FAFT zero-shift patch ladder. The original E3 model and mixer sources stay frozen."""

from math import prod

import torch
from torch import nn
from torch.nn import functional as F

from .data import CONTROLS, FIELDS, GRID, STATIC
from .mixers import FieldAligned, SpatialAblation, phases, translate, weights
from .model import AxisAttention, Block

PATCH = (2, 2, 2)


def token_grid(grid, patch):
    if (
        len(grid) != 3
        or len(patch) != 3
        or any(type(d) is not int or d not in (1, 2) for d in patch)
    ):
        raise ValueError("Invalid spatial patch")
    if any(n <= 0 or n % d for n, d in zip(grid, patch, strict=True)):
        raise ValueError("Patches must tile the grid")
    return tuple(n // d for n, d in zip(grid, patch, strict=True))


def patchify(x, patch=PATCH):
    """Non-overlapping tiles, channel then dx,dy,dz. A unit tile just moves C last."""
    *lead, c, xn, yn, zn = x.shape
    nx, ny, nz = token_grid((xn, yn, zn), patch)
    a, b, d = patch
    pieces = x.reshape(*lead, c, nx, a, ny, b, nz, d)
    return pieces.permute(*range(len(lead)), -6, -4, -2, -7, -5, -3, -1).flatten(-4)


def unpatchify(x, patch=PATCH):
    *lead, nx, ny, nz, p = x.shape
    volume = prod(patch)
    if len(patch) != 3 or any(type(d) is not int or d not in (1, 2) for d in patch) or p % volume:
        raise ValueError("Invalid patch width")
    a, b, d = patch
    pieces = x.reshape(*lead, nx, ny, nz, p // volume, a, b, d)
    return pieces.permute(*range(len(lead)), -4, -7, -3, -6, -2, -5, -1).reshape(
        *lead, p // volume, nx * a, ny * b, nz * d
    )


class ParallelAttention(AxisAttention):
    """One extra key/value for each closed endpoint, none for the SOL."""

    def __init__(self, *, channels, tokens):
        super().__init__(channels, channels // 16)
        nx, ny, n = tokens
        if nx not in (18, 36) or ny not in (12, 24) or n not in (8, 16):
            raise ValueError("Unsupported TCV grid")
        self.closed = nx // 3
        radii = (torch.arange(self.closed, dtype=torch.float64) + 0.5) * (0.12 / nx) - 0.04
        offsets = torch.zeros_like(radii)
        self.register_buffer("phase", phases(offsets, ny), persistent=False)
        allowed = torch.ones(n, n + 2, dtype=torch.bool)
        allowed[:, n:] = False
        allowed[0, n] = allowed[-1, n + 1] = True
        self.register_buffer("allowed", allowed, persistent=False)

    def halos(self, x):
        closed = x[:, :, : self.closed]
        lower = translate(closed[..., -1, :], self.phase.conj())
        upper = translate(closed[..., 0, :], self.phase)
        return torch.stack((lower, upper), dim=-2)

    def forward(self, x):
        closed = x[:, :, : self.closed]
        n = self.allowed.size(0)
        extended = torch.cat((closed, self.halos(x)), dim=-2)
        q, k, v = self.qkv(extended).reshape(-1, n + 2, 3, self.heads, 16).permute(2, 0, 3, 1, 4)
        result = F.scaled_dot_product_attention(q[:, :, :n], k, v, attn_mask=self.allowed)
        left = self.out(result.transpose(1, 2).reshape(closed.shape))
        right = super().forward(x[:, :, self.closed :], 4)
        return torch.cat((left, right), dim=2)


class Binormal(nn.Module):
    """Per-bin maps, retaining all degrees of freedom at either y resolution."""

    def __init__(self, channels=96, *, ny=12):
        super().__init__()
        if ny not in (12, 24):
            raise ValueError("Unexpected binormal length")
        self.ny = ny
        if channels <= 0 or channels % 32:
            raise ValueError("Expected complete 32-channel Fourier groups")
        self.groups = channels // 32
        self.ends = weights(2, self.groups, 32, 32)
        self.middle = weights(ny // 2 - 1, self.groups, 32, 32, complex_pair=True)

    def forward(self, x):
        spec = torch.fft.rfft(x.float(), dim=3, norm="ortho").unflatten(-1, (self.groups, 32))
        ends = self.ends.to(spec.dtype)
        maps = torch.cat((ends[:1], torch.view_as_complex(self.middle), ends[1:]))
        out = torch.einsum("btxkzgi,kgio->btxkzgo", spec, maps)
        return torch.fft.irfft(out.flatten(-2), n=self.ny, dim=3, norm="ortho")


class PatchMix(FieldAligned):
    """Same FAFT projections and residuals; lengths now derive from the token grid."""

    def __init__(self, tokens):
        nn.Module.__init__(self)
        channels = 96
        self.down = nn.Linear(192, channels, bias=False)
        self.up = nn.Linear(channels, 192, bias=False)
        self.norms = nn.ModuleList(nn.LayerNorm(channels) for _ in range(3))
        self.radial = AxisAttention(channels, 6)
        self.binormal = Binormal(channels, ny=tokens[1])
        self.parallel = ParallelAttention(channels=channels, tokens=tokens)


class PatchBlock(SpatialAblation):
    def __init__(self, block, tokens):
        nn.Module.__init__(self)
        self.mix = PatchMix(tokens)
        self.time = block.time
        self.mlp = block.mlp
        self.norms = block.norms[3:]


class PatchM(nn.Module):
    """Use the original M creation order, including discarded axial spatial projections."""

    def __init__(self, patch):
        super().__init__()
        self.grid = GRID
        self.history = 4
        width = 192
        self.patch = tuple(patch)
        self.tokens = token_grid(self.grid, self.patch)
        volume = prod(self.patch)
        self.encoder = nn.Linear(len(FIELDS) * volume, width)
        self.condition = nn.Linear(sum(STATIC.values()) * volume + len(CONTROLS), width)
        self.position = nn.ParameterList(nn.Parameter(torch.empty(n, width)) for n in self.tokens)
        for pos in self.position:
            nn.init.normal_(pos, std=0.02)
        self.blocks = nn.ModuleList(Block(width, 6, history=self.history) for _ in range(6))
        self.norm = nn.LayerNorm(width)
        self.decoder = nn.Linear(width, len(FIELDS) * volume)

        for i, block in enumerate(self.blocks):
            self.blocks[i] = PatchBlock(block, self.tokens)
        self.variant = "faft-zero"
        self.stripe_diagnostics = True

    def encode(self, history, geometry, controls):
        batch = history.shape[0]
        if (
            history.shape != (batch, self.history, len(FIELDS), *self.grid)
            or geometry.shape != (batch, sum(STATIC.values()), *self.grid)
            or controls.shape != (batch, len(CONTROLS))
        ):
            raise ValueError(
                f"Expected {self.history} moment9 frames, static geometry and three controls"
            )
        x = self.encoder(patchify(history, self.patch))
        geo = patchify(geometry, self.patch)
        ctrl = controls[:, None, None, None, :].expand(*geo.shape[:-1], -1)
        static = self.condition(torch.cat((geo, ctrl), dim=-1))
        px, py, pz = self.position
        pos = px[:, None, None, :] + py[None, :, None, :] + pz[None, None, :, :]
        x = x + (static + pos.to(static.dtype))[:, None]
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, history, geometry, controls):
        latest = self.encode(history, geometry, controls)[:, -1]
        return unpatchify(self.decoder(self.norm(latest)), self.patch)
