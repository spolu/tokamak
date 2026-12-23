"""Frozen FAFT XL readouts and interventions for density–velocity alignment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from forecast.exports import digest
from freerun.inputs import endpoints

from .alignment import CASES, GROUPS, check, restore
from .transport import NAME, cases
from .xl import ORIGINS, directions, load, projection, sample, temporal_gates

SITE = 12
EPS = 0.02
PREVIOUS = (1, 8)


def quantities(z, scale, geo):
    """One predicted snapshot, in physical units; output order rho, H/1e20, G/1e20."""
    n = z[1, SITE, :, 8] * scale.std[1] + scale.mean[1]
    if torch.any(n <= 0):
        raise ValueError("Nonpositive ion density")
    phi = z[8, SITE, :, 7:10] * scale.std[8] + scale.mean[8]
    dy = torch.gradient(phi[:, 1], spacing=float(geo["y"][1] - geo["y"][0]))[0]
    dz = (phi[:, 2] - phi[:, 0]) / (geo["z"][9] - geo["z"][7])
    by, bz = torch.as_tensor(geo["b_i"][1:, SITE, :, 8], dtype=z.dtype)
    j, b = [torch.as_tensor(geo[k][SITE, :, 8], dtype=z.dtype) for k in ("jacobgeo", "bmag")]
    v = (by * dz - bz * dy) / (j * b)
    w = j.clone()
    w[[0, -1]] *= 0.5
    w /= w.sum()
    x, y = n - n @ w, v - v @ w
    g = (x * y) @ w / 1e20
    h = torch.sqrt((x.square() @ w) * (y.square() @ w)) / 1e20
    return torch.stack((g / h, h, g))


def modes(grad, x):
    """Derivatives for fractional amplitude and phase (radians), modes 1 to 11 only."""
    if x.shape != grad.shape or x.shape[-2] != 24:
        raise ValueError("Wrong spectral input")
    f, d = [np.fft.rfft(z, axis=-2)[..., 1:-1, :] for z in (x, grad)]
    p = (2 / 24) * (f * d.conj()).sum(-1)
    p = np.stack([p[..., 8, :], p[..., :8, :].sum(-2), p.sum(-2)], axis=-2)
    return np.stack((p.real, -p.imag), axis=-2)


def rotate(x, angle, mode=1):
    """Rotate only the newest potential mode on the observed shell, all z."""
    z = x.clone()
    phi = z[0, -1, 8, SITE]
    f = np.fft.rfft(phi.cpu().double().numpy(), axis=0)
    f[mode] *= np.exp(1j * angle)
    phi.copy_(torch.as_tensor(np.fft.irfft(f, n=24, axis=0), device=z.device, dtype=z.dtype))
    return z


def probe(model, args, geo, scale, probes):
    hist, g, c = args
    x = hist.detach().requires_grad_()
    params = [p for b in model.blocks for p in (b.mix.binormal.ends, b.mix.binormal.middle)]
    gates = x.new_zeros((6, 17), requires_grad=True)
    for p in params:
        p.requires_grad_(True)
    with temporal_gates(model, gates):
        y = model(x, g, c)[0]
    newest = x[0, -1].detach().cpu().double().requires_grad_()
    original = quantities(newest, scale, geo)
    z = y.detach().cpu().double().requires_grad_()
    obs = quantities(z, scale, geo)
    raw = x[0, :, :, SITE].detach().cpu().double().numpy()
    head, spec, signal, reference = [], [], [], []
    for i in range(2):
        keep = i == 0
        (direct,) = torch.autograd.grad(original[i], newest, retain_graph=keep)
        reference.append(modes(direct.numpy()[:, SITE], raw[-1]))
        (adj,) = torch.autograd.grad(obs[i], z, retain_graph=keep)
        grad, heads, *weights = torch.autograd.grad(
            y, [x, gates, *params], adj.to(y), retain_graph=keep
        )
        signal.append(modes(grad[0, :, :, SITE].cpu().double().numpy(), raw))
        head.append(heads.cpu().double().numpy())
        spec.append(projection(weights, probes))
    for p in params:
        p.requires_grad_(False)
    return {
        "level": obs.detach().numpy(),
        "input": original.detach().numpy(),
        "observed_modes": np.stack(reference),
        "response": np.stack(signal),
        "heads": np.stack(head),
        "maps": np.stack(spec),
    }


@torch.no_grad()
def edits(model, args, geo, scale, selected):
    hist, g, c = args
    gates = hist.new_zeros((6, 17))

    def evaluate(x):
        return quantities(model(x, g, c)[0].cpu().double(), scale, geo).numpy()

    step = np.stack([evaluate(rotate(hist, sign * EPS)) for sign in (-1, 1)])
    cuts = []
    head = []
    with temporal_gates(model, gates):
        for sign in (-1, 1):
            gates[selected] = sign * EPS
            head.append(evaluate(hist))
        for index in [(selected[0], j) for j in range(17)] + [PREVIOUS]:
            gates.zero_()
            gates[index] = -1
            cuts.append(evaluate(hist))
    return {
        "edits": np.stack(cuts),
        "head_fd": (head[1] - head[0]) / (2 * EPS),
        "phase_fd": (step[1] - step[0]) / (2 * EPS),
    }


def read(out, group):
    info = json.loads((out / "done.json").read_bytes())
    if info["group"] != group or info["checkpoint"] != [NAME, endpoints()[NAME]["sha256"]]:
        raise ValueError("Wrong panel or checkpoint")
    files = [f"{r.sid}-{t}.npz" for r in CASES[GROUPS[group]] for t in ORIGINS[group]]
    if set(info["files"]) != set(files):
        raise ValueError("Missing probes")
    measurements = []
    for name in files:
        if digest(out / name) != info["files"][name]:
            raise ValueError("Changed observation")
        with np.load(out / name, allow_pickle=False) as rec:
            measurements.append(dict(rec))
    return {k: np.stack([r[k] for r in measurements]) for k in measurements[0]}


def pick(heads):
    power = np.mean(heads[:, 0] ** 2, axis=0)
    return tuple(map(int, np.unravel_index(power.argmax(), power.shape)))


def run(root, cache, group, device):
    out = cache / group
    check(root, out)
    data = restore(cache)
    if not (cache / "fit/done.json").is_file():
        raise ValueError("First complete the direct observations")
    selected = pick(read(cache / "pilot", "pilot")["heads"]) if group == "validation" else None
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    model, panel, _, delta = load(root, device)
    scale = panel.scales.fields
    probes = np.stack(list(directions(delta)))
    files = {}
    for case, geo in cases(root, panel, group):
        i = CASES.index(case.case)
        for t in ORIGINS[group]:
            check(root, out)
            args = sample(case, t, panel, device)
            record = probe(model, args, geo, scale, probes)
            # Outcome is read only after the clean forecast and its gradients.
            observed = np.array([[data[k][i, j] for k in ("rho", "H", "G")] for j in (t, t + 1)])
            np.testing.assert_allclose(observed[0], record["input"], rtol=3e-5, atol=2e-6)
            record["truth"] = observed[1]
            if selected is not None:
                record.update(edits(model, args, geo, scale, selected))
            if not all(np.isfinite(v).all() for v in record.values()):
                raise FloatingPointError("Invalid measurement")
            path = out / f"{case.case.sid}-{t}.npz"
            with path.open("xb") as f:
                np.savez(f, **record)
            files[path.name] = digest(path)
        print(case.case.sid, len(files), "observations checked", flush=True)
    with (out / "done.json").open("x") as f:
        json.dump(
            {
                "group": group,
                "device": device,
                "files": files,
                "selected": selected,
                "checkpoint": model.endpoint,
            },
            f,
        )
    if group == "pilot":
        print(
            "pilot block,head (one-based)",
            [v + 1 for v in pick(read(out, group)["heads"])],
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("group", choices=("pilot", "validation"))
    cli.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    run(**vars(cli.parse_args()))
