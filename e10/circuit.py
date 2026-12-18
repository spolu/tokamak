"""Trace a prior-frame potential probe through temporal heads into predicted electron M0."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from forecast.exports import cohort

from .experiment import Forecast, write
from .probe import PHI, REGIONS, drive, model_and_identity, pilot, samples, transform


def trace(model, x, g, c, *, clamp=None, replace=None):
    """Expose the input of each temporal output projection, before the heads mix.

    clamp: replace the newest attention write at each block by its unperturbed value.
    replace: replace selected latest head outputs by their current-token value vectors.
    """
    if clamp is not None and replace is not None:
        raise ValueError("Only one intervention at a time")
    hooks = []
    heads = []
    writes = []
    values = []

    def value(module, args, out):
        # qkv operates on [batch,x,y,z,time,width]; v is the final third.
        values.append(out[..., -1, :].chunk(3, dim=-1)[2])

    def record(module, args):
        a = args[0]
        layer = len(heads)
        heads.append(a)
        if replace is not None:
            mask = replace[layer].repeat_interleave(a.shape[-1] // model.blocks[layer].time.heads)
            latest = torch.where(mask, values[layer], a[..., -1, :])
            return (torch.cat((a[..., :-1, :], latest.unsqueeze(-2)), dim=-2),)

    def cut(module, args, out):
        writes.append(out[:, -1:].detach().clone())
        if clamp is not None:
            return torch.cat((out[:, :-1], clamp[len(writes) - 1]), dim=1)

    try:
        for block in model.blocks:
            if replace is not None:
                hooks.append(block.time.qkv.register_forward_hook(value))
            hooks.append(block.time.out.register_forward_pre_hook(record))
            hooks.append(block.time.register_forward_hook(cut))
        return model(x, g, c), heads, writes
    finally:
        for hook in hooks:
            hook.remove()


def head_response(f, metric):
    # Electron density, radial potential probe, same region as the main finite difference.
    field = 0
    x = f.x.detach().requires_grad_(True)
    result, heads, writes = trace(f.model, x, f.g, f.c)
    p = result.detach().cpu().numpy()[0].astype("f8")
    v = drive(0)
    target = metric.tangent(p, v, 0)[field]
    window = np.zeros_like(target)
    area = REGIONS["interior"]
    window[area] = target[area]
    denom = np.sum(window**2)
    if denom == 0:
        raise ValueError("Null readout")
    direction = torch.as_tensor(window, dtype=x.dtype, device=x.device)
    stimulus = torch.as_tensor(v / f.phi_std, dtype=x.dtype, device=x.device)
    score = (result[0, field] * direction).sum()
    grad, *routes = torch.autograd.grad(score, [x, *heads])
    lags = (grad[0, :, PHI] * stimulus).sum((1, 2, 3)).cpu().numpy()[::-1].astype("f8")
    with torch.no_grad():
        perturb = torch.zeros_like(x)
        perturb[:, -2, PHI] = stimulus
        plus, hp, _ = trace(f.model, x + perturb, f.g, f.c, clamp=writes)
        minus, hm, _ = trace(f.model, x - perturb, f.g, f.c, clamp=writes)
        error = max((z - result).abs().max().item() for z in (plus, minus))
        if error > 1e-4:
            raise ValueError("Unblocked path into the current frame")
        terms = []
        for block, g, a, b in zip(f.model.blocks, routes, hp, hm, strict=True):
            # Charge a path once, at its first crossing to t. The adjoint g includes
            # all remaining computation, including later current-to-current attention.
            change = (a[..., -1, :] - b[..., -1, :]) * 0.5
            z = (change * g[..., -1, :]).reshape(
                -1, block.time.heads, change.shape[-1] // block.time.heads
            )
            terms.append(z.sum((0, 2)).cpu().numpy().astype("f8"))
        return {
            "lag_projection": lags,
            "head_projection": np.array(terms),
            "denominator": denom,
            "blocked_max_abs": error,
        }


def run(args):
    torch.set_num_threads(6)
    model, identity = model_and_identity("h1", args.checkpoint, args.sha256)
    model.requires_grad_(False).to(args.device)
    scales = transform(identity)
    begin = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    for case in cohort("pilot"):
        sample, metric = pilot(args.inputs, case, identity)
        for t, h, g, c, _ in samples(sample, scales):
            f = Forecast(model, args.device, h, g, c, scales["fields"].std[PHI])
            obs = head_response(f, metric)
            write(args.output / f"{case.sid}-{t}.json", obs)
            print(
                case.sid,
                t,
                round(obs["lag_projection"][1] / obs["denominator"], 5),
                round(obs["head_projection"].sum() / obs["denominator"], 5),
                round(time.monotonic() - begin, 2),
                flush=True,
            )
    write(args.output / "done.json", {"seconds": time.monotonic() - begin, "device": args.device})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(parser.parse_args())
