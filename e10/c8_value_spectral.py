"""E10-C8-V: fixed binormal convolutions on the primary physical features."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from forecast import exports
from scipy.linalg import solve

from . import c8_heads as hd
from . import c8_kinetic as kn
from . import c8_stencil as st
from . import c8_study as study
from . import c8_value_fit as fit
from . import c8_value_replay as replay
from . import c8_values as v
from .c8 import require

POSITIONS = (11, 61, 111, 161)
W = 8 * len(v.PHYS)
INPUTS = {
    "density": np.arange(W, W + 2),
    "potential": np.arange(W + 2, W + 4),
    "pair": np.arange(W, W + 4),
    "raw": v.columns(v.RAW),
    "all": np.arange(W),
}
TYPES = ("local", "ring")
RULES = ("self", *(method + "_" + name for name in INPUTS for method in TYPES))
MODES = hd.GRID[1] // 2 + 1


def compact(fields):
    z = fields[..., v.columns(("common", "phi"))].reshape(*fields.shape[:-1], 2, 2, 2, 2)
    mean = z.mean(axis=(-3, -1)).reshape(*fields.shape[:-1], 4)
    return np.concatenate([fields[..., :W], mean], axis=-1)


def spectrum(a):
    x = a.reshape(*a.shape[:-2], *hd.GRID, -1)
    return np.fft.rfft(x, axis=-3, norm="ortho")


def matrix(a):
    # [x,k,z,c] -> [k,x*z,c]
    return spectrum(a).transpose(1, 0, 2, 3).reshape(MODES, -1, a.shape[-1])


def gram(x, y):
    m = matrix(np.column_stack([x, y]))
    return m.conj().transpose(0, 2, 1) @ m


def real_cov(g):
    return g[0].real + g[-1].real + 2 * g[1:-1].real.sum(0)


def operator(g, idx, level):
    """Orthogonal FFT. Use the same real-space RMS penalty for every convolution tap."""
    real = real_cov(g)
    target = np.arange(W + 4, W + 4 + st.WIDTH)
    local = kn.ridge(real, idx, target)
    scale = np.sqrt(np.diag(real)[idx] / hd.GRID[1])
    require((scale > 0).all(), "Constant feature")
    coefficients = []
    for k, data in enumerate(g):
        a = data[np.ix_(idx, idx)] / scale[:, None] / scale[None, :]
        b = data[np.ix_(idx, target)] / scale[:, None]
        a.flat[:: len(idx) + 1] += kn.RIDGE
        beta = solve(a, b, assume_a="pos") / scale[:, None]
        if level and k == 0:
            beta.fill(0)
        coefficients.append(beta)
    return local, np.stack(coefficients)


def apply(x, coeff):
    if coeff.ndim == 2:
        return x @ coeff
    y = np.einsum("...xkzc,kcd->...xkzd", spectrum(x), coeff)
    return np.fft.irfft(y, axis=-3, n=hd.GRID[1], norm="ortho").reshape(*x.shape[:-1], st.WIDTH)


def calibrate(root, model, scales, r, device, check):
    total = 0
    for item in st.pilots(root, scales, check):
        grid = v.Grid.load(root, item)
        for p in hd.POSITIONS:
            check()
            args = v.arguments(item, p, scales, device)
            saved = []
            attn = model.blocks[st.LAYER].time
            h = attn.qkv.register_forward_hook(lambda m, a, y, d=saved: d.append(y))
            try:
                model(*args)
            finally:
                h.remove()
            z = saved[0].chunk(3, -1)[2][..., st.SL].reshape(hd.PATCHES, 8, st.WIDTH)
            a = z[:, -2:].transpose(0, 1).cpu().double().numpy() @ r.T
            x = compact(v.physical(item.fields[-200:][p - 1 : p + 1], grid))
            total += np.stack(
                [gram(kn.center(x[1]), kn.center(a[1])), gram(x[1] - x[0], a[1] - a[0])]
            )
        print(item.case.sid, "ring calibration", flush=True)
    return total


def phase(z):
    # complex phase of the second pilot axis relative to the first
    k = matrix(z)
    cross = k[:, :, 1] * k[:, :, 0].conj()
    return np.column_stack((np.square(abs(k)).sum(1), cross.real.sum(1), cross.imag.sum(1)))


def measure(tape, fields, r, coefs, pc, truth, check, args, direct):
    values = v.ordered(tape) @ r.T
    inv = np.linalg.inv(r.T)
    scores = []
    checks = []
    cosines = []
    errors = []
    zero = tape.predict(tape.message * 0)
    scores.append(
        np.r_[
            np.square(tape.message @ r.T).sum(),
            study.energy(zero - tape.forecast),
            study.energy(zero - truth),
        ]
    )
    for i, models in enumerate(coefs):
        y = kn.center(values[0]) if i == 0 else values[0] - values[1]
        x = kn.center(fields[0]) if i == 0 else fields[0] - fields[1]
        q = pc[i]
        cosines.append(phase(y @ q))

        def powers(a, basis=q):
            return [np.square(a).sum(), np.square(a @ basis).sum()]

        residual = [powers(y)]
        for name, ids in INPUTS.items():
            for method, b in zip(TYPES, models[name], strict=True):
                check()
                residual.append(powers(apply(x[:, ids], b) - y))
                if i == 0:
                    continue
                estimate = apply(fields[:, :, ids], b)
                candidate = replay.weighted(tape.attention, estimate - estimate[:1]) @ inv
                output = tape.predict(candidate)
                if direct and method == "ring" and name in ("pair", "all"):
                    checks.append(study.compare(tape.direct(args, candidate), output))
                scores.append(
                    np.r_[
                        np.square((candidate - tape.message) @ r.T).sum(),
                        study.energy(output - tape.forecast),
                        study.energy(output - truth),
                    ]
                )
        errors.append(residual)
    return {
        "scores": np.stack(scores),
        "sse": np.array(errors),
        "phase": np.stack(cosines),
        "base": study.energy(tape.forecast - truth),
        "direct": max(checks, default=0.0),
    }


@torch.inference_mode()
def run(root, weights, folder, device):
    out = folder / "spectral"

    def check():
        v.guard(root, out)

    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    r = v.project(model)
    start = time.monotonic()
    models, original = fit.fits(folder / "pilot")
    pc = [record["q"][:, :2] for record in models]
    pilot = calibrate(root, model, scales, r, device, check)
    maps = []
    for i, g in enumerate(pilot):
        ids = np.r_[np.arange(W), v.Y]
        real = original["gram"].sum(0)[i][np.ix_(ids, ids)]
        actual = real_cov(g)
        keep = np.r_[np.arange(W), np.arange(W + 4, len(actual))]
        residual = np.linalg.norm(real - actual[np.ix_(keep, keep)]) / np.linalg.norm(real)
        require(residual < 1e-10, "Parseval disagreement")
        maps.append({name: operator(g, cols, i == 0) for name, cols in INPUTS.items()})
        for name in ("raw", "all"):
            np.testing.assert_allclose(
                maps[i][name][0], models[i]["models"][name], atol=1e-9, rtol=1e-7
            )
    manifest = {}
    for item, _, _ in hd.histories(root, "heads", scales, markers, files, check):
        grid = v.Grid.load(root, item)
        require(len(item.frame) == 200, "Tail support")
        for p in POSITIONS:
            check()
            history = item.fields[p - 7 : p + 1]
            args = tuple(
                torch.from_numpy(a[None]).to(device)
                for a in (
                    scales.fields.apply(history, 1),
                    scales.geometry.apply(item.geometry, 0),
                    scales.controls.apply(item.controls, 0),
                )
            )
            tape = st.capture(model, args)
            fields = compact(v.physical(history, grid))[::-1]
            truth = scales.fields.apply(item.fields[p + 1], 0).astype(float)
            name = f"{item.case.sid}-{p}.npz"
            manifest[name] = hd.persist(
                out,
                name,
                **measure(
                    tape, fields, r, maps, pc, truth, check, args, p == 11 and item.case.power == 1
                ),
            )
        print(item.case.sid, "seconds", round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        "heads",
        device,
        manifest,
        positions=POSITIONS,
        rules=RULES,
        fit=exports.digest(folder / "pilot/done.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(**vars(parser.parse_args()))
