"""Frozen XL: warm-origin flux and through-time derivatives of the first operator call."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from forecast.exports import digest, verify_file
from freerun import fidelity, radial, runner, score

from e0 import reference
from e10.transport import NAME, cases
from e10.xl import directions, load, projection, sample, temporal_gates

from .dataset import ORIGINS, SITE, STEPS, TRAIN, guard
from .dataset import load as load_panel

ORIGIN = 99
H = 10
EPS = 0.01
NULLS = 16


def flux(z, scale, geo):
    """Differentiable joint time/y covariance. z: predicted [time,9,X,Y,Z] in scaled units."""
    ix, iz = reference.midplane(geo["x"], geo["z"])
    if int(ix[1]) != SITE or iz != 8:
        raise ValueError("Wrong reference plane")
    ni = z[:, 1, SITE, :, iz] * scale.std[1] + scale.mean[1]
    phi = z[:, 8, SITE, :, iz - 1 : iz + 2] * scale.std[8] + scale.mean[8]
    dy = torch.gradient(phi[..., 1], dim=1, spacing=float(geo["y"][1] - geo["y"][0]))[0]
    dz = (phi[..., 2] - phi[..., 0]) / (geo["z"][iz + 1] - geo["z"][iz - 1])
    by, bz = torch.tensor(geo["b_i"][1:, SITE, :, iz], dtype=z.dtype)
    j, b = [torch.tensor(geo[k][SITE, :, iz], dtype=z.dtype) for k in ("jacobgeo", "bmag")]
    vel = (by * dz - bz * dy) / (j * b)
    w = j.clone()
    w[[0, -1]] *= 0.5
    w /= w.sum()
    n0 = (ni @ w).mean()
    v0 = (vel @ w).mean()
    return (((ni - n0) * (vel - v0)) @ w).mean() / 1e20


def measured(fields, geo):
    p = radial.midplane(fields, geo, [SITE])
    n, v, w = p.fields[:, 1, 0], p.exb[:, 0], p.weight[0]
    return float(np.mean(((n - np.mean(n @ w)) * (v - np.mean(v @ w))) @ w) / 1e20)


@torch.no_grad()
def trajectory(model, state, geo, controls, steps):
    sequence = list(state[0].unbind())
    for _ in range(steps):
        x = torch.stack(sequence[-4:])[None]
        sequence.append(model(x, geo, controls)[0])
    path = torch.stack(sequence)
    for z in path[4:].cpu().numpy():
        if runner.stop_reason(z):
            raise ValueError("Forecast stopped")
    return path


def backward(model, path, g, c, scale, geo, probes):
    """Exact chain rule, one transition graph resident at a time. No optimizer."""
    steps = len(path) - 4
    y = path[4:].detach().cpu().double().requires_grad_()
    obs = flux(y, scale, geo)
    (raw,) = torch.autograd.grad(obs, y)
    adj = torch.zeros_like(path)
    adj[4:] = raw.to(path)
    params = [
        p for block in model.blocks for p in (block.mix.binormal.ends, block.mix.binormal.middle)
    ]
    gates = path.new_zeros((len(model.blocks), model.blocks[0].time.heads), requires_grad=True)
    for t in reversed(range(steps)):
        hist = path[t : t + 4].detach().requires_grad_()
        if t:
            predicted = model(hist[None], g, c)[0]
            (contribution,) = torch.autograd.grad(predicted, hist, adj[t + 4])
        else:
            for p in params:
                p.requires_grad_(True)
            with temporal_gates(model, gates):
                predicted = model(hist[None], g, c)[0]
            contribution, head, *weights = torch.autograd.grad(
                predicted, [hist, gates, *params], adj[t + 4]
            )
            for p in params:
                p.requires_grad_(False)
        if not torch.allclose(predicted.detach(), path[t + 4], atol=2e-5, rtol=2e-5):
            raise ValueError("Replayed step changed")
        adj[t : t + 4] += contribution
    return (
        obs.item(),
        adj[:4].cpu().double().numpy(),
        head.cpu().double().numpy(),
        projection(weights, probes),
    )


def pattern(history):
    """Fluctuations at each lag, radius and z. Zero y mean; no background rescaling."""
    return history - history.mean(axis=-2, keepdims=True)


def rotations(phi, rng):
    """Random phases per frequency and ring, coherent across z and lags. Preserve y spectra."""
    spec = np.fft.rfft(phi, axis=-2)
    for _ in range(NULLS):
        theta = rng.uniform(-np.pi, np.pi, (1, phi.shape[1], spec.shape[2], 1))
        phase = np.exp(1j * theta)
        phase[:, :, 0] = 1
        phase[:, :, -1] = rng.choice([-1, 1], (1, phi.shape[1], 1))
        yield np.fft.irfft(spec * phase, n=phi.shape[-2], axis=-2)


def project(grad, fluct, controls):
    phi = grad[:, 8]
    response = np.sum(grad * fluct, axis=(-2, -1))
    return {
        "phi": response[:, 8],
        "joint": response.sum(1),
        "random": np.einsum("txyz,ntxyz->ntx", phi, controls),
        "phi_energy": (phi**2).sum((-2, -1)),
        "all_energy": (grad**2).sum((1, 3, 4)),
    }


def saved(root, files, run):
    """Authenticate and align the existing E3 warm forecast."""
    key = f"{NAME}/{run.case.sid}.npz"
    path = root / "fidelity/panel" / key
    verify_file(path, {"bytes": files[key]["size"], "sha256": files[key]["sha256"]})
    with np.load(path, allow_pickle=False) as rec:
        z, reason = score.unpack(rec, run, NAME)
    if reason or len(z) != 100:
        raise ValueError("Incomplete E3 replay")
    return z


def run(root, panel_dir, out, device):
    guard(root, out)
    if out.exists():
        raise FileExistsError(out)
    data, _ = load_panel(panel_dir)
    model, panel, _, delta = load(root, device)
    scale = panel.scales.fields
    probes = np.stack(list(directions(delta)))
    files, _, _ = fidelity.evidence(root / "free2/w01")
    out.mkdir(mode=0o700, parents=True)
    hashes = {}
    for i, (run, geo) in enumerate(cases(root, panel, "validation")):
        guard(root, out)
        z = saved(root, files, run)
        truth, pred = [], []
        for h in STEPS:
            fields = z[:h] * scale.std[:, None, None, None] + scale.mean[:, None, None, None]
            pred.append(measured(fields, geo))
            truth.append(measured(run.fields[ORIGIN + 1 : ORIGIN + 1 + h], geo))
        np.testing.assert_allclose(
            truth, data["target"][TRAIN + i, ORIGINS == ORIGIN, :, 0][0], rtol=1e-10
        )
        hist, g, c = sample(run, ORIGIN, panel, device)
        seq = trajectory(model, hist, g, c, H)
        fluct = pattern(hist[0].cpu().double().numpy())
        controls = np.stack(list(rotations(fluct[:, 8], np.random.default_rng(815 + i))))
        row = {"target": truth, "saved": pred}
        for h in (1, H):
            val, grad, head, weights = backward(model, seq[: 4 + h], g, c, scale, geo, probes)
            local = project(grad, fluct, controls)
            orig = (
                seq[4 : 4 + h].cpu().double().numpy() * scale.std[:, None, None, None]
                + scale.mean[:, None, None, None]
            )
            np.testing.assert_allclose(val, measured(orig, geo), rtol=1e-10, atol=1e-10)
            local.update(value=val, head=head, spectral=weights)
            row.update({f"h{h}_{k}": v for k, v in local.items()})
        # Central finite differences of the preselected x=10 perturbation, newest frame only.
        for sign in (-1, 1):
            changed = hist.clone()
            changed[0, -1, 8, 10] += torch.as_tensor(
                sign * EPS * fluct[-1, 8, 10], device=device, dtype=hist.dtype
            )
            new = trajectory(model, changed, g, c, H)[4:].cpu().double()
            row[f"edit{sign}"] = [flux(new[:h], scale, geo).item() for h in (1, H)]
        if not all(np.isfinite(v).all() for v in row.values()):
            raise ValueError("Invalid measurement")
        dest = out / (run.case.sid + ".npz")
        with dest.open("xb") as f:
            np.savez(f, **row)
        hashes[dest.name] = digest(dest)
        print(run.case.sid, "forecast and sensitivities checked", flush=True)
    with (out / "done.json").open("x") as f:
        json.dump(
            {"files": hashes, "device": device, "checkpoint": model.endpoint}, f, allow_nan=False
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("panel_dir", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    run(**vars(cli.parse_args()))
