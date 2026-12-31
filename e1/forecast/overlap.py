"""O222: radial stride one within each side of the TCV separatrix."""

import torch
from torch import nn

from . import patches
from .data import CONTROLS, FIELDS, GRID, STATIC

SEPARATRIX = 12
CLOSED = SEPARATRIX - 1
TOKENS = (34, 12, 8)


def _pairs(region):
    left, right = region[..., :-1, :, :], region[..., 1:, :, :]
    return torch.stack((left, right), dim=-3).flatten(-4, -3)


def patchify(x):
    """Lay out adjacent pairs consecutively for the standard C,dx,dy,dz packer."""
    if x.shape[-3:] != GRID:
        raise ValueError("Expected the native TCV grid")
    closed, sol = x[..., :SEPARATRIX, :, :], x[..., SEPARATRIX:, :, :]
    return patches.patchify(torch.cat((_pairs(closed), _pairs(sol)), dim=-3))


def _average(region):
    left, right = region.unflatten(-3, (-1, 2)).unbind(-3)
    interior = (right[..., :-1, :, :] + left[..., 1:, :, :]) * 0.5
    return torch.cat((left[..., :1, :, :], interior, right[..., -1:, :, :]), dim=-3)


def unpatchify(x):
    """Average in FP32, keeping the single prediction at each region endpoint."""
    if x.shape[-4:-1] != TOKENS:
        raise ValueError("Expected the O222 token grid")
    pairs = patches.unpatchify(x).float()
    closed, sol = pairs[..., : 2 * CLOSED, :, :], pairs[..., 2 * CLOSED :, :, :]
    return torch.cat((_average(closed), _average(sol)), dim=-3)


class OverlapM(patches.PatchM):
    """Keep M222 weights and global radial attention; resize x positions and closed halos."""

    def __init__(self):
        super().__init__(patches.PATCH)
        self.tokens = TOKENS
        self.position[0] = nn.Parameter(torch.empty(TOKENS[0], self.encoder.out_features))
        nn.init.normal_(self.position[0], std=0.02)
        for block in self.blocks:
            parallel = block.mix.parallel
            parallel.closed = CLOSED
            # Zero shift has unit phase for every closed pair and binormal frequency.
            parallel.phase = parallel.phase.new_ones((CLOSED, parallel.phase.size(1)))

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
