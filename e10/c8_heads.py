"""E10: read the actual 34 history messages and replace heads one at a time."""

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from forecast import data, e5_panel, exports, moment13
from forecast.model import rotate
from freerun import fidelity, inputs, setup

from . import c8
from .c8 import require
from .xl import temporal_gates

LAYERS = (1, 2)  # zero based internally
HEADS, WIDTH = 17, 32
NAMES = tuple(f"B{b + 1}.H{h + 1:02}" for b in LAYERS for h in range(HEADS))
GRID = tuple(n // 2 for n in data.GRID)
PATCHES = int(np.prod(GRID))
POSITIONS = tuple(range(9, 190, 10))
KINETIC = tuple(c for c in exports.cohort("validation") if c.power == 1)


def guard(root, out):
    c8.guard(root, out)
    for p in (
        out.parent.parent,
        root / "inspect-c8",
        root / "eddies",
        exports.SPLIT.parent / "results/E10/c8/heads",
    ):
        require(not any(os.path.lexists(p / k) for k in ("STOP", "HOLD")), "Stopped")


def prepare(root, weights, device):
    torch.set_num_threads(3)
    setup.frozen()
    markers = inputs.prepare(root / "h1/receipts").validation
    files = c8.archive(root)
    model, scales = c8.restore(weights, files, markers)
    return model.to(device), scales, markers, files


def cases(group):
    if group == "pilot":
        return exports.cohort("pilot")
    if group == "labeled":
        return KINETIC
    if group == "heads":
        return exports.cohort("validation")
    raise ValueError("Bad group")


def histories(root, group, scales, markers, files, check):
    """Only pilot and fixed validation rosters. Verify M3 against the same export as moment9."""
    validation = exports.cohort("validation")
    pilots = group == "pilot"
    ids = (
        dict(zip(e5_panel.training(), scales.markers, strict=True))
        if pilots
        else dict(zip(validation, markers, strict=True))
    )
    receipts = root / "h1/receipts"
    proofs = {} if pilots else fidelity.tails(root / "fig11", validation)
    for case in cases(group):
        check()
        m3 = None
        if group != "heads":
            base = root / ("inputs" if pilots else "eddies/inputs")
            item = data.load(base, case)
            require(item.marker_sha256 == ids[case], "Wrong full export")
            folder = base / case.prefix / "extended"
            cols = moment13.columns(json.loads((folder / "index.json").read_bytes()))
            src = np.load(folder / "fields.npy", mmap_mode="r", allow_pickle=False)
            m3 = src[-200:][:, cols]
            require(m3.shape == (200, 4, *data.GRID) and np.isfinite(m3).all(), "Incomplete M3")
        if not pilots:
            record = fidelity.window(receipts, root / "fig11", case, ids[case], proofs[case.sid])
            if m3 is not None:
                for name in ("fields", "frame", "time_s", "revision"):
                    np.testing.assert_array_equal(getattr(record, name), getattr(item, name)[-200:])
                np.testing.assert_array_equal(item.geometry, record.geometry)
            item = record
        np.testing.assert_array_equal(np.diff(item.frame[-200:]), np.ones(199))
        yield item, m3, None if pilots else c8.warm(root, files, item)[0].copy()


def arguments(item, pos, scales, device):
    frame = item.fields[-200:]
    require(pos in POSITIONS and frame.shape[0] == 200, "Origin")
    return tuple(
        torch.from_numpy(a[None]).to(device)
        for a in (
            scales.fields.apply(frame[pos - 7 : pos + 1], 1),
            scales.geometry.apply(item.geometry, 0),
            scales.controls.apply(item.controls, 0),
        )
    )


def correct_target(item, pos, scales):
    return torch.from_numpy(scales.fields.apply(item.fields[-200:][pos + 1], 0)[None])


@contextmanager
def hooks(model, qkv, merged):
    refs = []
    try:
        for b in LAYERS:
            attn = model.blocks[b].time
            refs.append(attn.qkv.register_forward_hook(lambda m, a, r, k=b: qkv.__setitem__(k, r)))
            refs.append(
                attn.out.register_forward_pre_hook(lambda m, a, k=b: merged.__setitem__(k, a[0]))
            )
        yield
    finally:
        for ref in refs:
            ref.remove()


def decode(attn, packed, output):
    """Rebuild last-query rotary attention independently in double precision on CPU."""
    length = packed.shape[-2]
    heads, width = attn.heads, attn.out.in_features // attn.heads
    x = packed.reshape(-1, length, 3, heads, width)
    q = x[:, -1:, 0].cpu().double().transpose(1, 2)
    k = x[:, :, 1].cpu().double().transpose(1, 2)
    v = x[:, :, 2].cpu().double().transpose(1, 2)
    co, si = [t[:length].cpu().double() for t in (attn.cos, attn.sin)]
    q, k = rotate(q, co[-1:], si[-1:]), rotate(k, co, si)
    weights = ((q * k).sum(-1) / np.sqrt(width)).softmax(-1)
    expected = (weights[..., None] * v).sum(-2)
    got = output[..., -1, :].reshape(-1, heads, width).cpu().double()
    error = float((got - expected).norm() / got.norm())
    require(error < 5e-5, "Last query not reconstructed")
    return (got - v[:, :, -1]).float().numpy(), weights.mean(0).flip(-1).numpy(), error


def capture(model, args, *, spatial):
    qkv, merged = {}, {}
    with hooks(model, qkv, merged):
        forecast = model(*args).cpu()
    decoded = [decode(model.blocks[b].time, qkv[b], merged[b]) for b in LAYERS]
    messages = np.concatenate([r[0] for r in decoded], axis=1)
    attn = np.concatenate([r[1] for r in decoded], axis=0)
    error = max(r[2] for r in decoded)
    single = None
    if spatial:
        qkv.clear()
        merged.clear()
        with hooks(model, qkv, merged):
            c8.shortened(model, args, 1)
        single = np.concatenate(
            [
                qkv[b][..., -1, :].chunk(3, -1)[2].reshape(-1, HEADS, WIDTH).cpu().numpy()
                for b in LAYERS
            ],
            axis=1,
        )
    return forecast, messages, single, attn, error


def intervention(model, args, target, head):
    gates = args[0].new_zeros((6, HEADS))
    if head < len(NAMES):
        layer, column = divmod(head, HEADS)
        gates[LAYERS[layer], column] = -1
    else:
        gates[LAYERS[head - len(NAMES)]] = -1
    with temporal_gates(model, gates):
        return c8.fields_mse(model(*args).cpu(), target)


def persist(out, filename, **arrays):
    require(all(np.isfinite(v).all() for v in arrays.values()), "Nonfinite records")
    path = out / filename
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return exports.digest(path)


def save(out, group, device, manifest, **extra):
    with (out / "done.json").open("x") as f:
        json.dump(
            dict(checkpoint=c8.CHECKPOINT, device=device, group=group, files=manifest, **extra),
            f,
            sort_keys=True,
            allow_nan=False,
        )


def records(folder, group, positions):
    info = json.loads((folder / "done.json").read_bytes())
    require(info["group"] == group and info["checkpoint"] == c8.CHECKPOINT, "Bad probe manifest")
    files = info["files"]
    require(
        set(files) == {f"{case.sid}-{p}.npz" for case in cases(group) for p in positions},
        "Incomplete records",
    )
    for case in cases(group):
        for pos in positions:
            name = f"{case.sid}-{pos}.npz"
            path = folder / name
            require(exports.digest(path) == files[name], "Changed probe")
            with np.load(path, allow_pickle=False) as rec:
                yield case, pos, dict(rec)


@torch.inference_mode()
def run(root, weights, out, group, device):
    def check():
        guard(root, out)

    check()
    model, scales, markers, files = prepare(root, weights, device)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = {}
    measure_heads = group == "heads"
    for item, m3, warm in histories(root, group, scales, markers, files, check):
        for p in c8.ORIGINS if measure_heads else POSITIONS:
            check()
            args = arguments(item, p, scales, device)
            full, delta, spatial, attention, err = capture(model, args, spatial=not measure_heads)
            require(delta.shape == (PATCHES, 34, WIDTH), "Patch shape")
            np.testing.assert_allclose(attention.sum(1), 1.0, atol=1e-12)
            result = {"attention": attention, "error": np.array(err)}
            if warm is not None and p == 99:
                replay = float(np.sqrt(np.mean((full[0].double().numpy() - warm) ** 2)))
                require(replay < 5e-5, "Warm replay failed")
                result["replay"] = np.array(replay)
            target = correct_target(item, p, scales)
            result["mse"] = c8.fields_mse(full, target)
            if measure_heads:
                errors = []
                for h in range(len(NAMES) + len(LAYERS)):
                    check()
                    errors.append(intervention(model, args, target, h))
                result["edited"] = np.stack(errors)
            else:
                result.update(
                    delta=delta,
                    spatial=spatial,
                    m3=m3[p],
                    states=item.fields[-200:][p - 7 : p + 2],
                    standardized=args[0][0].cpu().numpy(),
                    target=target[0].numpy(),
                )
            name = f"{item.case.sid}-{p}.npz"
            manifest[name] = persist(out, name, **result)
            if p in c8.ORIGINS:
                print(
                    name,
                    "attention rms",
                    f"{err:.3g}",
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    check()
    save(out, group, device, manifest)
    print(group, "done", len(manifest), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--group", choices=("pilot", "labeled", "heads"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    run(**vars(parser.parse_args()))
