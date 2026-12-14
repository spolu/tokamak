"""Budget-matched direct actuator-conditioned pilot control, not the published checkpoint."""

import torch
from torch import nn


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv1d(5, 24, 5, stride=3, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 20, 72),
            nn.GELU(),
        )
        self.controls = nn.Linear(20 * 8, 24)
        self.decoder = nn.LSTM(24, 72, batch_first=True)
        self.profile = nn.Linear(72, 240)

    def forward(self, initial, mask, trace, coords):
        r = (coords - coords[:, :1]) / (coords[:, -1:] - coords[:, :1])
        x = torch.cat((initial, mask, r[..., None]), -1)
        hidden = self.encode(x.transpose(1, 2)).unsqueeze(0)
        controls = self.controls(trace.reshape(-1, 11, 160))
        out, _ = self.decoder(controls, (hidden, torch.zeros_like(hidden)))
        return self.profile(out[:, 1:]).reshape(-1, 10, 120, 2)
