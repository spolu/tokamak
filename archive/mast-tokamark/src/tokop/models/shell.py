"""Track B on manufactured 64-cell geometry only. Not a real-shot flux estimator."""

import torch
from torch import nn

from tokop.models.operator import WIDTH, Step
from tokop.physics.balance import advance, profiles


class FaceFlows(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.step = Step(kind)
        self.head = nn.Linear(2 * WIDTH, 2)
        self.register_buffer("scales", torch.tensor([1e18, 1e3], dtype=torch.float32))

    def forward(self, state, volume, radii, encoded):
        physical = profiles(state, volume)
        scaled = physical / physical.new_tensor([500.0, 2e19])
        h = self.step(scaled, torch.ones_like(scaled), radii, encoded)
        pairs = torch.cat((h[:, :-1], h[:, 1:]), -1)
        return self.head(pairs) * self.scales

    def rollout(self, initial, volume, radii, trace, sources, outer):
        outputs = []
        interventions = 0
        state = initial
        for u, net, loss in zip(
            self.step.encode(trace).unbind(1), sources.unbind(1), outer.unbind(1), strict=True
        ):
            faces = self(state, volume, radii, u)
            state, limited = advance(state, faces, net, loss)
            interventions = interventions + limited
            outputs.append(state)
        return torch.stack(outputs, 1), interventions
