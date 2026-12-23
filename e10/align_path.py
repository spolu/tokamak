"""Separate the density and velocity paths into the forecast alignment readout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from forecast.exports import digest

from .align_xl import ORIGINS, SITE, modes, quantities, read
from .alignment import check
from .transport import cases
from .xl import load, projection, sample, temporal_gates


def density(model, args, geo, scale, delta):
    hist, g, c = args
    x = hist.detach().requires_grad_()
    params = [p for b in model.blocks for p in (b.mix.binormal.ends, b.mix.binormal.middle)]
    gate = hist.new_zeros((6, 17), requires_grad=True)
    for p in params:
        p.requires_grad_(True)
    with temporal_gates(model, gate):
        y = model(x, g, c)[0]
    z = y.detach().cpu().double().requires_grad_()
    values = quantities(z, scale, geo)
    (adj,) = torch.autograd.grad(values[0], z)
    # rho uses ion density and potential only. Stop the potential (velocity) path at output.
    adj[8] = 0
    if adj[[0, 2, 3, 4, 5, 6, 7]].count_nonzero():
        raise ValueError("Unexpected alignment dependence")
    grad, heads, *weights = torch.autograd.grad(y, [x, gate, *params], adj.to(y))
    for p in params:
        p.requires_grad_(False)
    return {
        "level": values.detach().numpy(),
        "heads": heads.cpu().double().numpy(),
        "maps": projection(weights, delta[None])[0],
        "response": modes(
            grad[0, :, :, SITE].cpu().double().numpy(), hist[0, :, :, SITE].cpu().double().numpy()
        ),
    }


def run(root, cache, device):
    check(root, cache)
    folder = cache / "paths"
    folder.mkdir(mode=0o700, exist_ok=False)
    model, panel, _, delta = load(root, device)
    files = {}
    for group in ("pilot", "validation"):
        clean = read(cache / group, group)
        rows = []
        for case, geo in cases(root, panel, group):
            check(root, folder)
            for t in ORIGINS[group]:
                args = sample(case, t, panel, device)
                rows.append(density(model, args, geo, panel.scales.fields, delta))
        result = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        np.testing.assert_allclose(result["level"], clean["level"], rtol=3e-5, atol=2e-6)
        p = folder / f"{group}.npz"
        with p.open("xb") as f:
            np.savez(f, **result)
        files[p.name] = digest(p)
        print(group, len(rows), "density paths checked", flush=True)
    with (folder / "done.json").open("x") as f:
        json.dump({"checkpoint": model.endpoint, "files": files}, f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    run(**vars(cli.parse_args()))
