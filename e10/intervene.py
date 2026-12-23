"""Finite FAFT interventions at one fixed validation history per run, without refitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from forecast.exports import digest

from e0.physics import EV, MASS

from .transport import cases, readout
from .xl import directions, load, sample, temporal_gates

T = 86
STEP = 0.02


def redistribute(history, scales, cell, lag, amplitude):
    """Change b−a by amplitude eV at z=8; use opposite native M2 increments."""
    if lag not in range(4) or cell not in (11, 12, 13):
        raise ValueError("Bad lag or shell")
    if history.shape[:3] != (1, 4, 9):
        raise ValueError("Invalid history")
    result = history.clone()
    patch = result[0, 3 - lag, :, cell, :, 8]
    mean, std = map(torch.as_tensor, (scales.mean, scales.std))
    x = patch.double() * std[:, None] + mean[:, None]
    n = x[1]
    if (n <= 0).any():
        raise ValueError("Nonpositive ion density")
    delta = n * (2 * EV / (3 * MASS["ion"])) * torch.as_tensor(amplitude, dtype=n.dtype)
    if ((x[5] - delta) * n <= x[3].square()).any() or (x[7] + delta <= 0).any():
        raise ValueError("Invalid redistribution")
    patch[5] -= (delta / std[5]).to(patch)
    patch[7] += (delta / std[7]).to(patch)
    return result


def set_bin(model, index, clean, vector, gain):
    module = model.blocks[0].mix.binormal
    array = module.middle[index - 1] if index else module.ends[0]
    step = np.stack((vector.real, vector.imag), axis=-1) if index else vector.real
    array.copy_(clean + gain * torch.as_tensor(step, dtype=array.dtype, device=array.device))


@torch.no_grad()
def edits(model, args, geo, scale, probes, truth):
    device = args[0].device
    gates = args[0].new_zeros((6, 17))
    cpu = args[0].cpu()
    output = {}

    def score(name, history=None):
        pred = (
            model(args[0] if history is None else history.to(device), *args[1:])[0].cpu().double()
        )
        values = readout(pred, scale, geo)
        output[name] = [values[x].item() for x in ("P", "X", "Q")] + [
            float((pred - truth).square().mean())
        ]

    score("intact")
    module = model.blocks[0].mix.binormal
    for k in (0, 3):
        clean = (module.middle[k - 1] if k else module.ends[0]).clone()
        # Equal signed distances along the trained direction and the first matched rotation.
        try:
            for i, d in enumerate(probes):
                for sign in (-1, 1):
                    set_bin(model, k, clean, d[0, k], sign * STEP)
                    score(f"bin{k}_{i}_{sign}")
        finally:
            (module.middle[k - 1] if k else module.ends[0]).copy_(clean)
    with temporal_gates(model, gates):
        for gain in (-STEP, STEP):
            gates[1, 8] = gain
            score(f"head_{gain}")
        for h in range(17):
            gates.zero_()
            gates[1, h] = -1
            score(f"cut_{h}")
    # ±3 eV changes Tparallel by ∓2 and Tperp by ±1 eV. One shell, one time at a time.
    for cell, lag in [(11, 0), (12, 0), (13, 0), (12, 1), (12, 2), (12, 3)]:
        for sign in (-1, 1):
            score(f"gap{cell}_{lag}_{sign}", redistribute(cpu, scale, cell, lag, sign * 3.0))
    rng = np.random.default_rng(815)
    for i in range(4):
        pattern = rng.permutation(np.repeat([-1.0, 1.0], 12))
        for sign in (-1, 1):
            score(f"mixed{i}_{sign}", redistribute(cpu, scale, 12, 0, sign * 3 * pattern))
    return output


def run(root, out, device):
    if out.exists():
        raise FileExistsError(out)
    model, panel, _, delta = load(root, device)
    stream = directions(delta)
    probes = (next(stream), next(stream))
    out.mkdir(mode=0o700, parents=True)
    files = {}
    for case, geo in cases(root, panel, "validation"):
        if any(p.exists() for p in (out / "HOLD", root / "HOLD", Path("HOLD"), Path("e1/HOLD"))):
            raise RuntimeError("Hold")
        scale = panel.scales.fields
        args = sample(case, T, panel, device)
        target = torch.from_numpy(scale.apply(case.fields[T + 1], 0)).double()
        result = edits(model, args, geo, scale, probes, target)
        observed = readout(target, scale, geo)
        result["truth"] = [observed[k].item() for k in ("P", "X", "Q")] + [0.0]
        p = out / (case.case.sid + ".json")
        with p.open("x") as f:
            json.dump(result, f, allow_nan=False)
        files[p.name] = digest(p)
        print(case.case.sid, "checked", len(result) - 1, "forwards", flush=True)
    with (out / "done.json").open("x") as f:
        json.dump({"checkpoint": model.endpoint, "files": files, "device": device}, f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    run(**vars(cli.parse_args()))
