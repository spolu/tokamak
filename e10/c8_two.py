"""E10: replace B2.H11 at every query by the adjacent-token sigmoid formula."""

import argparse
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from forecast.model import rotate

from . import c8_head_report as prior
from . import c8_heads as hd
from . import c8_stencil as st
from . import c8_stencil_report as report
from . import c8_study as study
from .c8 import require


def adjacent(q, k, v):
    """Inputs [...,time,head width], after the rotary transform of Q and K."""
    logits = (q[..., 1:, :] * (k[..., :-1, :] - k[..., 1:, :])).sum(-1, keepdim=True) / q.shape[
        -1
    ] ** 0.5
    diff = v[..., :-1, :] - v[..., 1:, :]
    return torch.cat((v[..., :1, :], v[..., 1:, :] + logits.sigmoid() * diff), -2)


@contextmanager
def substitute(model):
    layer = model.blocks[st.LAYER].time
    stored = []

    def compute(module, args, result):
        q, k, v = (x[..., st.SL] for x in result.chunk(3, -1))
        co, si = layer.cos[: q.shape[-2]], layer.sin[: q.shape[-2]]
        stored.append(adjacent(rotate(q, co, si), rotate(k, co, si), v))

    def replace(module, args):
        a = args[0]
        return (torch.cat((a[..., : st.SL.start], stored.pop(), a[..., st.SL.stop :]), -1),)

    qkv = layer.qkv.register_forward_hook(compute)
    out = layer.out.register_forward_pre_hook(replace)
    try:
        yield
    finally:
        qkv.remove()
        out.remove()


@torch.inference_mode()
def run(root, weights, folder, device):
    out = folder / "two"

    def check():
        st.guard(root, out)

    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    existing = report.load(folder, "feedback")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {}
    start = time.monotonic()
    for i, (item, _, warm) in enumerate(hd.histories(root, "heads", scales, markers, files, check)):
        args = st.arguments(item, 99, scales, device)
        full = study.rollout(model, args, None, check)
        study.compare(full[0], warm)
        with substitute(model):
            edited = study.rollout(model, args, None, check)
        truth = scales.fields.apply(item.fields[100:104], 1).astype(float)
        np.testing.assert_allclose(
            np.square(full - truth).mean(axis=(-3, -2, -1)), existing["truth"][i, 0, 0], rtol=2e-4
        )
        name = f"{item.case.sid}-99.npz"
        manifest[name] = hd.persist(
            out,
            name,
            truth=np.square(edited - truth).mean(axis=(-3, -2, -1)),
            difference=np.square(edited - full).mean(axis=(-3, -2, -1)),
        )
        print(item.case.sid, "sigmoid seconds", round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(out, "heads", device, manifest, rule="two_tokens")


def reduce(folder):
    base = report.load(folder, "feedback")
    data = [r for _, _, r in hd.records(folder / "two", "heads", (99,))]
    truth = prior.joint(np.stack([r["truth"] for r in data]))
    delta = prior.joint(np.stack([r["difference"] for r in data]))
    full = prior.joint(base["truth"][:, 0, 0])
    removed = prior.joint(base["difference"][:, 0, 0])
    recovered = 1 - delta / removed
    error = truth / full - 1
    require(np.isfinite(error).all() and np.isfinite(recovered).all(), "Missing comparisons")
    return [
        {
            "rule": "two_tokens",
            "us": 2 * (t + 1),
            "field": field,
            **report.describe("recovery", recovered[:, t, i]),
            **report.describe("mse_change", error[:, t, i]),
            "below_intact": int((error[:, t, i] < 0).sum()),
            "mean_mse": float(truth[:, t, i].mean()),
            "intact_mean_mse": float(full[:, t, i].mean()),
        }
        for t in range(4)
        for i, field in enumerate(report.FIELDS)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--report", type=Path)
    a = parser.parse_args()
    if a.report is not None:
        prior.dump(a.report, "two", reduce(a.folder))
    else:
        run(a.root, a.weights, a.folder, a.device)
