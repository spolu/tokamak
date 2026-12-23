"""Frozen FAFT parameter and attention interventions. Inputs and raw derivatives stay private."""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from forecast import big
from forecast.exports import digest
from freerun import inputs, setup

from .probe import inspect
from .transport import NAME, WINDOW, cases, readout, reduce_window

# Within the authenticated 200-frame tails, zero-based indices of the LAST input frame.
ORIGINS = {"pilot": (23, 73, 123, 173), "validation": (36, 86, 136, 186)}
CONTROL_SEED = 815
NULLS = 16


def maps(block):
    m = block.mix.binormal
    a, b = [v.detach().cpu().numpy() for v in (m.ends, m.middle)]
    return np.concatenate([a[:1], b[..., 0] + 1j * b[..., 1], a[1:]])


def spectrum(model):
    return np.stack([maps(b) for b in model.blocks]).astype(np.complex128)


def directions(delta):
    """Rotate each real/complex output vector by a random signed permutation per group."""
    rng = np.random.default_rng(CONTROL_SEED)
    yield delta
    for _ in range(NULLS):
        size = (*delta.shape[:-2], 1, delta.shape[-1])
        order = np.argsort(rng.random(size), axis=-1)
        signs = 2 * rng.integers(2, size=size) - 1
        yield np.take_along_axis(delta, order, axis=-1) * signs


def weights(model, base):
    def encoder(m):
        return m.encoder.weight.detach().cpu().numpy().astype(float)

    w, w0 = encoder(model), encoder(base)
    delta = spectrum(model) - spectrum(base)
    rms = np.sqrt(np.mean(abs(delta) ** 2, axis=(-1, -2, -3)))
    # The real singleton bins and complex pairs have different initialization variances.
    relative = rms / np.sqrt(np.mean(abs(spectrum(base)) ** 2, axis=(-1, -2, -3)))
    rows = {}
    for key, a in [("initial", w0), ("trained", w), ("change", w - w0)]:
        obs = inspect(a)
        flat = a.T.reshape(9, -1)
        unit = flat / np.linalg.norm(flat, axis=1, keepdims=True)
        rows[key] = {
            "phi_overlap": obs["plane_overlap"],
            "gains": obs["gain"].tolist(),
            "cosines": (unit @ unit.T).tolist(),
        }
    return {"encoder": rows, "spectral_rms": rms.tolist(), "relative": relative.tolist()}, delta


@contextmanager
def temporal_gates(model, gates):
    """Gate each head's non-self contribution at the newest query. 0 intact, −1 self."""
    hooks = []
    values = {}

    def register(i, attn):
        def save_value(module, args, result):
            values[i] = result[..., -1, :].chunk(3, dim=-1)[2]

        def modify(module, args):
            a = args[0]
            current = a[..., -1, :]
            change = (current - values[i]) * gates[i].repeat_interleave(
                current.size(-1) // attn.heads
            )
            return (torch.cat([a[..., :-1, :], (current + change).unsqueeze(-2)], dim=-2),)

        hooks.append(attn.qkv.register_forward_hook(save_value))
        hooks.append(attn.out.register_forward_pre_hook(modify))

    try:
        for i, block in enumerate(model.blocks):
            register(i, block.time)
        yield
    finally:
        for hook in hooks:
            hook.remove()


def projection(grads, probes):
    """Real scalar derivative, not a complex bilinear product. One gate per block and bin."""
    ends = np.stack([g.detach().cpu().numpy() for g in grads[::2]])
    middle = np.stack([g.detach().cpu().numpy() for g in grads[1::2]])
    grad = np.concatenate([ends[:, :1], middle[..., 0] + 1j * middle[..., 1], ends[:, 1:]], axis=1)
    return np.einsum("lbgoi,dlbgoi->dlb", grad.conj(), probes).real


def sample(run, t, panel, device):
    # Never supply the following target, even to construct an intervention.
    frame = run.fields[-WINDOW:][t - 3 : t + 1]
    s = panel.scales
    arrays = (
        s.fields.apply(frame, 1),
        s.geometry.apply(run.geometry, 0),
        s.controls.apply(run.controls, 0),
    )
    return tuple(torch.from_numpy(a[None]).to(device) for a in arrays)


def probe(model, args, scale, geo, probes):
    params = [p for b in model.blocks for p in (b.mix.binormal.ends, b.mix.binormal.middle)]
    for p in params:
        p.requires_grad_(True)
    gates = args[0].new_zeros((len(model.blocks), model.blocks[0].time.heads), requires_grad=True)
    with temporal_gates(model, gates):
        forecast = model(*args)[0]
    # Differentiate physical readouts on CPU in FP64. Propagate their adjoints through FAFT in FP32.
    z = forecast.detach().cpu().double().requires_grad_()
    observables = readout(z, scale, geo)
    truth = reduce_window(
        (z.detach().numpy() * scale.std[:, None, None, None] + scale.mean[:, None, None, None])[
            None
        ],
        geo,
    )
    spec, heads = [], []
    for i, (name, value) in enumerate(observables.items()):
        np.testing.assert_allclose(value.item(), truth[name.split("_")[0]][1], rtol=1e-8, atol=1e-9)
        keep = i != len(observables) - 1
        (adj,) = torch.autograd.grad(value, z, retain_graph=keep)
        grad = torch.autograd.grad(forecast, [*params, gates], adj.to(forecast), retain_graph=keep)
        spec.append(projection(grad[:-1], probes))
        heads.append(grad[-1].cpu().numpy().astype(float))
    return {
        "names": list(observables),
        "level": [v.item() for v in observables.values()],
        "spectral": np.stack(spec),
        "temporal": np.stack(heads),
    }


def load(root, device):
    torch.set_num_threads(3)
    setup.frozen()
    panel = inputs.prepare(root / "h1/receipts")
    model = inputs.restore(root / "e3/weights", NAME, panel).requires_grad_(False)
    torch.manual_seed(17)
    obs, delta = weights(model, big.build("xl"))
    return model.to(device), panel, obs, delta


def run(root, out, group, device):
    if out.exists():
        raise FileExistsError(out)
    model, panel, obs, delta = load(root, device)
    probes = np.stack(list(directions(delta)))
    out.mkdir(mode=0o700, parents=True)
    start = time.monotonic()
    paths = {}
    for case, geo in cases(root, panel, group):
        for t in ORIGINS[group]:
            if any(
                p.exists() for p in [out / "HOLD", root / "HOLD", Path("HOLD"), Path("e1/HOLD")]
            ):
                raise RuntimeError("Hold")
            args = sample(case, t, panel, device)
            result = probe(model, args, panel.scales.fields, geo, probes)
            p = out / f"{case.case.sid}-{t}.npz"
            with p.open("xb") as f:
                np.savez(f, **result)
            paths[p.name] = digest(p)
            print(
                p.stem,
                np.round(result["level"][:3], 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    with (out / "done.json").open("x") as f:
        json.dump(
            {"checkpoint": model.endpoint, "weights": obs, "files": paths, "device": device},
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("group", choices=tuple(ORIGINS))
    cli.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    run(**vars(cli.parse_args()))
