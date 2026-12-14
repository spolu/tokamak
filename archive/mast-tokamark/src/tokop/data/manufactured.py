"""Analytic closed-axis heat pulse, no MAST signals or fitted geometry."""

import numpy as np
import torch

from tokop.data.windows import CONTROLS, PROFILES, Windows
from tokop.physics.balance import DT, advance, diffuse, inventories, profiles

STATS = dict(
    zip(
        PROFILES + CONTROLS,
        [{"mean": m, "std": s} for m, s in [(500, 300), (2e19, 1e19), (0, 1), (0, 1), (0, 1e4), (0, 1)]],
        strict=True,
    )
)


def pulse(count=12):
    r = (torch.arange(64, dtype=torch.float64) + 0.5) / 64
    volume = 0.04 + 0.08 * r
    phase = torch.arange(count, dtype=r.dtype)[:, None] / max(1, count - 1)
    initial = torch.stack(
        ((800 + 150 * phase) * (1 - 0.85 * r**2), (2.6 + 0.4 * phase - r**2) * 1e19), -1
    )
    source = torch.zeros(count, 10, 64, 2, dtype=r.dtype)
    # Specified deposition and mild prescribed outer losses; no other sources.
    source[:, :4, :, 1] = ((1 + phase) * 1e4 * torch.exp(-(((r - 0.35) / 0.04) ** 2)))[:, None]
    outer = torch.tensor([1e17, 100.0], dtype=r.dtype).expand(count, -1)
    state = inventories(initial, volume)
    history = [state]
    for net in source.unbind(1):
        flow = diffuse(state, volume, torch.tensor([1.0, 2.0], dtype=r.dtype))
        state, interventions = advance(state, flow, net, outer)
        assert not interventions
        history.append(state)
    return torch.stack(history, 1), volume, source, outer


def fixture(count=12):
    states, volume, source, _ = pulse(count)
    # Two midplane branches of a manufactured flux map. Never inferred from diagnostic index.
    coord = np.linspace(-1, 1, 120)
    radius = (np.arange(64) + 0.5) / 64
    p = profiles(states, volume).numpy()
    obs = np.apply_along_axis(lambda v: np.interp(abs(coord), radius, v), 2, p)
    obs[:, :, 3::19, :] = np.nan
    ctrl = np.zeros((count, 220, 4))
    ctrl[:, 20:, 2] = source[..., 1].sum(-1).repeat_interleave(20, dim=1).numpy()
    t = np.broadcast_to(np.arange(11)[None, :, None] * DT, (count, 11, 2))
    return Windows(
        -np.arange(1, count + 1),
        np.repeat("manufactured", count),
        np.zeros(count, int),
        np.full(count, DT),
        t[:, 0],
        obs[:, 0],
        np.broadcast_to(np.arange(220)[None, :, None] * DT / 20, ctrl.shape),
        ctrl,
        t[:, 1:],
        obs[:, 1:],
        np.tile(coord, (count, 1)),
        np.repeat("analytic_two_branch", count),
    )
