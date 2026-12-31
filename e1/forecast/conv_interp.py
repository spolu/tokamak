"""TCV FAFT-zero M with overlapping per-field encoding and interpolating readout."""

import torch
from torch import nn

from .data import CONTROLS, FIELDS, GRID, STATIC
from .patches import PATCH, PatchM

DYNAMIC = len(FIELDS) * 16
GEOMETRY = sum(STATIC.values()) * 4


def _extend(x, axis):
    """One halo cell on each side of [B,C,X,Y,Z]. Only closed rows wrap in z."""
    if axis == 4:
        closed = x.size(2) // 3
        inner, sol = x[:, :, :closed], x[:, :, closed:]
        low = torch.cat((inner[..., -1:], sol[..., :1]), dim=2)
        high = torch.cat((inner[..., :1], sol[..., -1:]), dim=2)
    elif axis == 3:
        low, high = x[:, :, :, -1:], x[:, :, :, :1]
    else:
        low, high = x[:, :, :1], x[:, :, -1:]
    return torch.cat((low, x, high), dim=axis)


def _pad(x):
    return _extend(_extend(_extend(x, 4), 3), 2)


def interpolate(x):
    """Cell centers at 2i+0.5. Extend z on each source radius before mixing across x."""
    for axis in (4, 3, 2):
        n = x.size(axis)
        halo = _extend(x, axis)
        center = 0.75 * x
        even = torch.add(center, halo.narrow(axis, 0, n), alpha=0.25)
        odd = torch.add(center, halo.narrow(axis, 2, n), alpha=0.25)
        x = torch.stack((even, odd), dim=axis + 1).flatten(axis, axis + 1)
    return x


class Encoder(nn.Module):
    out_features = DYNAMIC + GEOMETRY + 4

    def __init__(self):
        super().__init__()
        fields, static = len(FIELDS), sum(STATIC.values())
        self.dynamic = nn.Conv3d(fields, DYNAMIC, 4, stride=PATCH, groups=fields)
        self.geometry = nn.Conv3d(static, GEOMETRY, 4, stride=PATCH, groups=static)
        self.controls = nn.Linear(len(CONTROLS), 4)

    def forward(self, history, geometry, controls):
        batch, time = history.shape[:2]
        dyn = self.dynamic(_pad(history.flatten(0, 1))).movedim(1, -1)
        dyn = dyn.unflatten(0, (batch, time))
        geo = self.geometry(_pad(geometry)).movedim(1, -1)
        ctrl = self.controls(controls)[:, None, None, None, :].expand(*geo.shape[:-1], -1)
        static = torch.cat((geo, ctrl), dim=-1)[:, None].expand(*dyn.shape[:-1], -1)
        return torch.cat((dyn, static), dim=-1)


class ConvInterpM(PatchM):
    """Keep PatchM's seeded positions and six blocks. The patch now denotes stride."""

    def __init__(self):
        super().__init__(PATCH)
        del self.condition
        self.encoder = Encoder()
        self.decoder = nn.Conv3d(DYNAMIC, len(FIELDS), 3, groups=len(FIELDS))

    def encode(self, history, geometry, controls):
        batch = history.shape[0]
        if (
            history.shape != (batch, self.history, len(FIELDS), *GRID)
            or geometry.shape != (batch, sum(STATIC.values()), *GRID)
            or controls.shape != (batch, len(CONTROLS))
        ):
            raise ValueError(
                f"Expected {self.history} moment9 frames, static geometry and three controls"
            )
        x = self.encoder(history, geometry, controls)
        px, py, pz = self.position
        pos = px[:, None, None, :] + py[None, :, None, :] + pz[None, None, :, :]
        x = x + pos.to(x.dtype)
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, history, geometry, controls):
        latest = self.encode(history, geometry, controls)[:, -1]
        dynamic = self.norm(latest)[..., :DYNAMIC].movedim(-1, 1)
        return self.decoder(_pad(interpolate(dynamic)))
