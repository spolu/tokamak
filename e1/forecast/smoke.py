"""One real pilot forward/backward pass. No optimizer, training or validation data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import HISTORY, load, origins
from .exports import cohort
from .model import AxialT, rollout_loss
from .stats import fit


def pilot_sample(root):
    runs = [load(root, c) for c in cohort("pilot")]
    scales = fit(runs, "pilot")
    run = runs[0]
    eligible = origins(run.frame)
    t = eligible[len(eligible) // 2]
    frames = scales.fields.apply(run.fields[t - HISTORY + 1 : t + 2], 1)
    geometry = scales.geometry.apply(run.geometry, 0)
    controls = scales.controls.apply(run.controls, 0)
    return tuple(torch.from_numpy(a[None]) for a in (frames[:-1], geometry, controls, frames[-1:]))


def check(model, batch):
    h, g, c, y = batch
    loss = rollout_loss(model, h, g, c, y)
    loss.backward()
    if not torch.isfinite(loss) or any(
        p.grad is None or not p.grad.isfinite().all() for p in model.parameters()
    ):
        raise ValueError("Invalid loss or gradients")
    grad_norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters()]))
    if not (np.isfinite(grad_norm.item()) and grad_norm.item() > 0):
        raise ValueError("Invalid gradient norm")
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "input": list(h.shape),
        "target": list(y.shape),
        "initial_loss": loss.item(),
        "gradient_norm": grad_norm.item(),
        "gradient_tensors": sum(1 for _ in model.parameters()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(17)
    batch = pilot_sample(args.root)
    print(json.dumps(check(AxialT(), batch), allow_nan=False))
