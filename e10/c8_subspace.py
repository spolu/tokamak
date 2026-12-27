"""E10: remove only a pilot-identified conditional readout, with norm-matched controls."""

import argparse
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from . import c8
from . import c8_heads as hd
from . import c8_kinetic as kn
from . import c8_transfer as transfer
from .c8 import require

SEED, CONTROLS = 815, 8


def location(index):
    layer, h = divmod(index, hd.HEADS)
    return hd.LAYERS[layer], slice(h * hd.WIDTH, (h + 1) * hd.WIDTH)


def projection(model, index):
    b, sl = location(index)
    return model.blocks[b].time.out.weight[:, sl].detach().cpu().double().numpy()


def maps(output, coefficients):
    """All vectors are rows. W=U R so z=d Rᵀ is isometric to d Wᵀ."""
    _, r = np.linalg.qr(output)
    require(np.linalg.cond(r) < 1e6, "Singular output projection")
    readout = np.linalg.solve(r.T, coefficients)
    require(np.linalg.matrix_rank(readout) == readout.shape[1], "Rank-deficient readout")
    basis = np.linalg.qr(readout)[0]
    rng = np.random.default_rng(SEED)
    edits = []
    for i in range(CONTROLS + 1):
        if i == 0:
            dest = basis
        else:
            noise = rng.normal(size=basis.shape)
            dest = np.linalg.qr(noise - basis @ (basis.T @ noise))[0]
        # z @ basis @ dest.T is the residual-stream displacement; map back before intervention.
        edit = r.T @ basis @ np.linalg.solve(r, dest).T
        moved = edit @ output.T
        if i:
            ref = edits[0] @ output.T
            np.testing.assert_allclose(moved @ moved.T, ref @ ref.T, rtol=1e-10, atol=1e-11)
            np.testing.assert_allclose(moved @ ref.T, 0, atol=1e-11)
        wanted = coefficients if not i else np.zeros_like(coefficients)
        np.testing.assert_allclose(edit @ coefficients, wanted, rtol=1e-10, atol=1e-11)
        edits.append(edit)
    return np.stack(edits)


def displacement(d, x, selected, edits):
    residual = d - x @ selected["expected"]
    return residual @ edits


def labels(folder, selected, edits):
    """Score the fixed readout on centered messages before/after each edit."""
    h, k = int(selected["h"]), int(selected["k"])
    weights = selected["direction"]
    rows = []
    for _, _, rec in hd.records(folder / "labeled", "labeled", hd.POSITIONS):
        x = kn.latest(rec["states"][-2], rec["standardized"][-1])
        d = kn.center(rec["delta"][:, h])
        y = kn.center(kn.patch(kn.kinetic(rec["states"][-2], rec["m3"])[k : k + 1]))
        yhat = np.c_[x, d] @ weights
        effect = displacement(d, x, selected, edits) @ weights[kn.NX :]
        actual = np.concatenate([yhat[None], yhat[None] - effect])
        np.testing.assert_allclose(
            actual[1], np.c_[x, x @ selected["expected"]] @ weights, rtol=1e-9, atol=1e-10
        )
        np.testing.assert_allclose(
            actual[2:], np.broadcast_to(yhat, actual[2:].shape), rtol=1e-9, atol=1e-10
        )
        rows.append(np.square(actual - y).sum((1, 2)))
    return np.stack(rows).reshape(len(hd.KINETIC), len(hd.POSITIONS), CONTROLS + 2)


@contextmanager
def intervene(model, index, change):
    """One head, newest query only. Hook the input of the real output projection."""
    layer, sl = location(index)

    def hook(module, args):
        joined = args[0]
        last = joined[..., -1, :]
        edited = last[..., sl] - change.reshape_as(last[..., sl])
        updated = torch.cat((last[..., : sl.start], edited, last[..., sl.stop :]), -1)
        return (torch.cat((joined[..., :-1, :], updated.unsqueeze(-2)), -2),)

    handle = model.blocks[layer].time.out.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def run(root, weights, folder, out, device, density=False):
    def check():
        hd.guard(root, out)

    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    if density:
        selected, models = transfer.fit(folder)
    else:
        selected = kn.choice(folder / "fit")
    h, k = int(selected["h"]), int(selected["k"])
    output = projection(model, h)
    edits = maps(output, selected["direction"][kn.NX :])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = time.monotonic()
    if not density:
        skill = labels(folder, selected, edits)
        with np.load(folder / "validation.npz", allow_pickle=False) as rec:
            np.testing.assert_allclose(skill[:, :, 0].sum(1), rec["head"][:, h, k], rtol=1e-9)
        check()
        hd.persist(out, "label.npz", skill=skill, h=h, k=k)
    manifest = {}
    for item, _, warm in hd.histories(root, "heads", scales, markers, files, check):
        for p in c8.ORIGINS:
            check()
            args = hd.arguments(item, p, scales, device)
            intact, msg, spatial, _, _ = hd.capture(model, args, spatial=density)
            if p == 99:
                require(
                    np.sqrt(np.mean((intact[0].double().numpy() - warm) ** 2)) < 5e-5,
                    "Warm replay failed",
                )
            x = kn.latest(item.fields[-200:][p], args[0][0, -1].cpu().numpy())
            d = kn.center(msg[:, h])
            changes = displacement(d, x, selected, edits)
            extra = {}
            if density:
                history = args[0][0].cpu().numpy()
                pred = transfer.predictions(models, x, history, msg, spatial, changes[0])
                np.testing.assert_allclose(pred[-1, :, :8], pred[1, :, :8], rtol=1e-8, atol=1e-9)
            # Norms in the 544-dimensional residual stream. Verify after rounding the edits to FP32.
            small = np.linalg.qr(output)[1]
            changes = changes.astype(np.float32)
            norms = np.linalg.norm(changes @ small.T, axis=-1)
            mismatch = np.max(np.abs(norms[1:] / norms[0] - 1))
            require(mismatch < 1e-5, "Activation control mismatch")
            target = hd.correct_target(item, p, scales)
            if density:
                extra["decoding"] = transfer.score(pred, history, target[0].numpy())
            scores = [c8.fields_mse(intact, target)]
            for change in changes:
                check()
                with intervene(model, h, torch.from_numpy(change).to(device)):
                    scores.append(c8.fields_mse(model(*args).cpu(), target))
            name = f"{item.case.sid}-{p}.npz"
            manifest[name] = hd.persist(
                out,
                name,
                mse=np.stack(scores),
                mismatch=mismatch,
                moved=norms[0] @ norms[0],
                total=np.square(d @ small.T).sum(),
                **extra,
            )
        print(item.case.sid, "seconds", round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(out, "heads", device, manifest, h=h, k=k, seed=SEED, controls=CONTROLS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--density", action="store_true")
    run(**vars(parser.parse_args()))
