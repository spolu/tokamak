"""E10-C8-V: exact spatial path sums and new rank/frequency substitutions in B2.H11."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from forecast import exports

from . import c8_heads as hd
from . import c8_stencil as st
from . import c8_study as study
from . import c8_value_fit as fit
from . import c8_value_replay as replay
from . import c8_values as v
from .c8 import require

POSITIONS = (39, 89, 139, 189)
BRANCHES = ("shortcut", "radial", "binormal", "parallel")
PATHS = (
    "input",
    *(f"B1_{k}" for k in BRANCHES),
    "B1_time",
    "B1_mlp",
    *(f"B2_{k}" for k in BRANCHES),
    "scale",
)
BANDS = {"mean": (0,), "one": (1,), "two": (2,), "high": (3, 4, 5, 6)}
SEED = 815
CONTROLS = 8
RULES = (
    "self",
    "rank2",
    *(f"control_{i}" for i in range(CONTROLS)),
    "mean",
    "low",
    "mean_low",
    "high",
    *(f"remove_{n}" for n in PATHS),
)


def bands(message):
    z = message.reshape(*hd.GRID, -1)
    spectrum = np.fft.rfft(z, axis=1)
    out = {}
    for key, ids in BANDS.items():
        part = np.zeros_like(spectrum)
        part[:, ids] = spectrum[:, ids]
        out[key] = np.fft.irfft(part, n=hd.GRID[1], axis=1).reshape(message.shape)
    np.testing.assert_allclose(sum(out.values()), message, atol=1e-11)
    np.testing.assert_allclose(
        sum(np.sum(a * a) for a in out.values()), np.sum(message**2), rtol=1e-12
    )
    return out


def decompose(weights, branches, inv, projected):
    """For every lag, Δ(s x) = mean(s) Δx + mean(x) Δs, where s is inverse std."""
    common = weights * (inv + inv[:1]) * 0.5
    pieces = [replay.weighted(common, part - part[:1]) for part in branches]
    pieces.append(replay.weighted(weights * (inv - inv[:1]) * 0.5, projected + projected[:1]))
    return np.stack(pieces)


def capture(model, args, r):
    first, second = model.blocks[:2]
    norm = second.norms[0]
    w = second.time.qkv.weight.chunk(3, 0)[2][st.SL].cpu().double().numpy()
    m = (r @ w) * norm.weight.cpu().double().numpy()
    m -= m.mean(1, keepdims=True)
    stored, refs = {}, []

    def pre(key, module, projection):
        def save(mod, args):
            if key in stored:
                return
            a = args[0][0].reshape(8, hd.PATCHES, -1).cpu().double().numpy()
            stored[key] = (a @ projection.T)[::-1]
            if key == "final":
                stored["inverse"] = (np.var(a, axis=-1) + norm.eps)[::-1] ** -0.5

        refs.append(module.register_forward_pre_hook(save))

    try:
        pre("initial", first.mix, m)
        pre("after_spatial", first.norms[0], m)
        pre("after_time", first.norms[1], m)
        pre("after_mlp", second.mix, m)
        pre("final", norm, m)
        for b, blk in enumerate((first, second)):
            op = m @ blk.mix.up.weight.cpu().double().numpy()
            for k, layer in enumerate((*blk.mix.norms, blk.mix.up)):
                pre((b, k), layer, op)
        tape = st.capture(model, args)
    finally:
        for ref in refs:
            ref.remove()

    def terms(b):
        yield stored[b, 0]
        for i in range(1, 4):
            yield stored[b, i] - stored[b, i - 1]

    branches = [
        stored["initial"],
        *terms(0),
        stored["after_time"] - stored["after_spatial"],
        stored["after_mlp"] - stored["after_time"],
        *terms(1),
    ]
    parts = decompose(tape.attention, branches, stored["inverse"], stored["final"])
    m = tape.message @ r.T
    mismatch = float(np.linalg.norm(parts.sum(0) - m) / np.linalg.norm(m))
    require(mismatch < 1e-4 and len(parts) == len(PATHS), "Spatial decomposition mismatch")
    return tape, parts, mismatch


def substitutions(m, parts, pc):
    rng = np.random.default_rng(SEED)
    band = bands(m)
    raw = {"self": np.zeros_like(m), "rank2": (m @ pc) @ pc.T}
    for i in range(CONTROLS):
        q = np.linalg.qr(rng.normal(size=pc.shape))[0]
        raw[f"control_{i}"] = (m @ q) @ q.T
    low = band["one"] + band["two"]
    raw.update(mean=band["mean"], low=low, mean_low=low + band["mean"], high=band["high"])
    for k, x in zip(PATHS, parts, strict=True):
        raw["remove_" + k] = m - x
    require(tuple(raw) == RULES, "Missing substitutions")
    return raw, np.array([np.sum(a * a) for a in band.values()])


@torch.inference_mode()
def run(root, weights, folder, device):
    out = folder / "spatial"

    def check():
        v.guard(root, out)

    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    r = v.project(model)
    inv = np.linalg.inv(r.T)
    fitted, _ = fit.fits(folder / "pilot")
    pc = fitted[1]["q"][:, :2]
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = {}
    for item, _, _ in hd.histories(root, "heads", scales, markers, files, check):
        for p in POSITIONS:
            check()
            args = hd.arguments(item, p, scales, device)
            tape, parts, mismatch = capture(model, args, r)
            m = tape.message @ r.T
            variants, power = substitutions(m, parts, pc)
            truth = scales.fields.apply(item.fields[p + 1], 0).astype(float)
            shares = np.einsum("ipd,pd->i", parts, m)
            scores = []
            checks = []
            for key, estimate in variants.items():
                check()
                replace = estimate @ inv
                pred = tape.predict(replace)
                if (
                    p == POSITIONS[0]
                    and item.case.power == 1
                    and key in ("rank2", "low", "remove_B2_binormal")
                ):
                    checks.append(study.compare(tape.direct(args, replace), pred))
                scores.append(
                    np.r_[
                        np.square(m - estimate).sum(),
                        study.energy(pred - tape.forecast),
                        study.energy(pred - truth),
                    ]
                )
            name = f"{item.case.sid}-{p}.npz"
            manifest[name] = hd.persist(
                out,
                name,
                base=study.energy(tape.forecast - truth),
                scores=np.stack(scores),
                shares=shares,
                power=power,
                mismatch=mismatch,
                direct=max(checks, default=0.0),
            )
            print(name, "seconds", round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        "heads",
        device,
        manifest,
        positions=POSITIONS,
        rules=RULES,
        paths=PATHS,
        seed=SEED,
        fit=exports.digest(folder / "pilot/done.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(**vars(parser.parse_args()))
