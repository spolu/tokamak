"""E10-C8-V: pilot-only PCA, physical correspondences and linear operators for V."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from forecast import exports

from . import c8, probe
from . import c8_heads as hd
from . import c8_kinetic as kn
from . import c8_stencil as st
from . import c8_values as v
from .c8 import require


def moments(x, values, r):
    """Newest and preceding patches in time order. Changes are newest minus preceding."""
    z = np.concatenate((x, values @ r.T), axis=-1)
    level = kn.center(z[-1])
    change = z[-1] - z[-2]
    return np.stack((level.T @ level, change.T @ change))


def principal(gram):
    c = gram[v.N :, v.N :]
    energy, q = np.linalg.eigh(c)
    require(energy.min() > 0, "Degenerate projected coordinates")
    return q[:, ::-1]


def correlations(gram, q):
    # Standardize each physical contrast after the orthogonal Haar transform.
    directions = probe.directions()
    count = len(v.PHYS)
    g = gram[: count * 8, v.N :] @ q
    dot = np.einsum("pi,cpr->cir", directions, g.reshape(count, 8, -1))
    cov = gram[: count * 8, : count * 8].reshape(count, 8, count, 8)
    variance = np.einsum("cpck,pi,ki->ci", cov, directions, directions)
    total = np.diag(q.T @ gram[v.N :, v.N :] @ q)
    require((variance > 0).all() and (total > 0).all(), "Missing contrast")
    return (dot / np.sqrt(variance[..., None] * total)).reshape(-1, len(q))


def train(gram):
    q = principal(gram)
    corr = correlations(gram, q)
    index = np.abs(corr).argmax(0)
    q *= np.sign(corr[index, np.arange(len(q))])
    models = {k: kn.ridge(gram, v.columns(names), v.Y) for k, names in v.VIEWS.items()}
    reverse = kn.ridge(gram, v.Y, np.arange(v.N))
    return {"q": q, "matches": index, "models": models, "reverse": reverse}


def fits(folder):
    meta = json.loads((folder / "done.json").read_bytes())
    require(
        meta["checkpoint"] == c8.CHECKPOINT
        and meta["group"] == "pilot"
        and tuple(meta["positions"]) == hd.POSITIONS
        and meta["cases"] == [c.sid for c in exports.cohort("pilot")]
        and exports.digest(folder / "fit.npz") == meta["files"]["fit.npz"],
        "Wrong calibration",
    )
    with np.load(folder / "fit.npz", allow_pickle=False) as rec:
        pooled = rec["gram"].sum(0)
        stats = dict(rec)
    return [train(g) for g in pooled], stats


def audit(order, truth):
    require(order.shape == (8, hd.PATCHES, st.WIDTH), "Wrong patch order")
    check = np.einsum("ip,ipd->pd", truth.attention, order) - order[0]
    diff = np.linalg.norm(check - truth.message) / np.linalg.norm(truth.message)
    require(diff < 1e-4, "Misaligned values")
    return float(diff)


@torch.inference_mode()
def calibrate(root, weights, out, device):
    def check():
        v.guard(root, out)

    check()
    model, scales, _, _ = hd.prepare(root, weights, device)
    r = v.project(model)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    records, errors, ids = [], [], []
    start = time.monotonic()
    for item in st.pilots(root, scales, check):
        grid = v.Grid.load(root, item)
        g = 0
        for p in hd.POSITIONS:
            check()
            args = v.arguments(item, p, scales, device)
            saved = {}
            hook = model.blocks[st.LAYER].time.qkv.register_forward_hook(
                lambda m, a, y, d=saved: d.__setitem__(0, y)
            )
            try:
                model(*args)
            finally:
                hook.remove()
            result = saved[0].chunk(3, -1)[2][..., st.SL].reshape(hd.PATCHES, 8, st.WIDTH)
            values = result[:, -2:].transpose(0, 1).cpu().double().numpy()
            fields = v.physical(item.fields[-200:][p - 1 : p + 1], grid)
            g += moments(fields, values, r)
            if p == 99:
                tape, parts = v.capture(model, args)
                np.testing.assert_allclose(v.ordered(tape)[:2], values[::-1], atol=2e-6)
                errors.append(v.path_terms(model, args, tape, parts, r))
        records.append(g)
        ids.append(item.case.sid)
        print(item.case.sid, round(time.monotonic() - start, 1), flush=True)
    check()
    hashes = {"fit.npz": hd.persist(out, "fit.npz", gram=np.stack(records), paths=np.stack(errors))}
    hd.save(out, "pilot", device, hashes, cases=ids, positions=hd.POSITIONS)
    fits(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    calibrate(**vars(parser.parse_args()))
