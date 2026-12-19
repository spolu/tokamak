"""Axial-T. Shapes use [batch, time, channels, radial, binormal, parallel]."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .data import CONTROLS, FIELDS, GRID, HISTORY, STATIC

CONTEXTS = (1, 2, 3, 4, 8, 16, 32)


def patchify(x):
    """[..., C, X, Y, Z] -> [..., X/2, Y/2, Z/2, C*8], channel then dx,dy,dz."""
    *lead, c, xn, yn, zn = x.shape
    if xn % 2 or yn % 2 or zn % 2:
        raise ValueError("Patch grid must be even")
    pieces = x.reshape(*lead, c, xn // 2, 2, yn // 2, 2, zn // 2, 2)
    return pieces.permute(*range(len(lead)), -6, -4, -2, -7, -5, -3, -1).flatten(-4)


def unpatchify(x):
    *lead, nx, ny, nz, p = x.shape
    if p % 8:
        raise ValueError("Invalid patch width")
    pieces = x.reshape(*lead, nx, ny, nz, p // 8, 2, 2, 2)
    return pieces.permute(*range(len(lead)), -4, -7, -3, -6, -2, -5, -1).reshape(
        *lead, p // 8, nx * 2, ny * 2, nz * 2
    )


def rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class AxisAttention(nn.Module):
    """Batch independent lines. Temporal attention alone uses rotary positions and a causal mask."""

    def __init__(self, width, heads, temporal=False, *, history=HISTORY):
        super().__init__()
        if heads < 1 or width < 1 or width % heads or (width // heads) % 2:
            raise ValueError("Need an even integer head width")
        self.heads = heads
        self.temporal = temporal
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        if temporal:
            d = width // heads
            angle = torch.outer(torch.arange(history), 10000.0 ** (-torch.arange(0, d, 2) / d))
            self.register_buffer("cos", angle.cos(), persistent=False)
            self.register_buffer("sin", angle.sin(), persistent=False)

    def forward(self, x, axis, *, mask=None):
        along = x.movedim(axis, -2)
        n, width = along.shape[-2:]
        q, k, v = (
            self.qkv(along)
            .reshape(-1, n, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        if self.temporal:
            cos, sin = self.cos[:n].to(q.dtype), self.sin[:n].to(q.dtype)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        values = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=self.temporal)
        return self.out(values.transpose(1, 2).reshape(along.shape)).movedim(-2, axis)


class Block(nn.Module):
    def __init__(self, width, heads, *, history=HISTORY):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(5))
        self.spatial = AxisAttention(width, heads)
        self.time = AxisAttention(width, heads, temporal=True, history=history)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x):
        # [B,T,x,y,z,D]; one shared QKV/output pair, three distinct pre-norms.
        for i in range(3):
            x = x + self.spatial(self.norms[i](x), i + 2)
        x = x + self.time(self.norms[3](x), 1)
        return x + self.mlp(self.norms[4](x))


class AxialT(nn.Module):
    def __init__(self, grid=GRID, width=192, heads=6, depth=6, *, history=HISTORY):
        super().__init__()
        if type(history) is not int or history not in CONTEXTS:
            raise ValueError("Unsupported history length")
        self.history = history
        if len(grid) != 3 or any(n <= 0 or n % 2 for n in grid) or depth < 1:
            raise ValueError("Invalid grid or depth")
        self.grid = tuple(grid)
        self.encoder = nn.Linear(len(FIELDS) * 8, width)
        self.condition = nn.Linear(sum(STATIC.values()) * 8 + len(CONTROLS), width)
        self.position = nn.ParameterList(nn.Parameter(torch.empty(n // 2, width)) for n in grid)
        for pos in self.position:
            nn.init.normal_(pos, std=0.02)
        self.blocks = nn.ModuleList(Block(width, heads, history=history) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.decoder = nn.Linear(width, len(FIELDS) * 8)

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
        x = self.encoder(patchify(history))
        geo = patchify(geometry)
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
        return unpatchify(self.decoder(self.norm(latest)))


def rollout_loss(model, history, geometry, controls, targets, *, recompute=False):
    """H-step MSE. Recompute full histories, retain the gradient through every prediction."""
    if (
        targets.ndim != history.ndim
        or targets.shape[0] != history.shape[0]
        or targets.shape[2:] != history.shape[2:]
        or targets.shape[1] < 1
    ):
        raise ValueError("Expected future frames shaped [batch,H,channels,x,y,z]")
    losses = []
    for lead, truth in enumerate(targets.unbind(1), start=1):
        if recompute:
            pred = checkpoint(model, history, geometry, controls, use_reentrant=False)
        else:
            pred = model(history, geometry, controls)
        pred = pred.float()
        if pred.shape != truth.shape:
            raise ValueError("Prediction shape mismatch")
        losses.append(F.mse_loss(pred, truth.float()))
        if lead < targets.shape[1]:
            history = torch.cat((history[:, 1:], pred[:, None]), dim=1)
    return torch.stack(losses).mean()
