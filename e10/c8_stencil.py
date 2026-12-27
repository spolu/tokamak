"""E10: mechanistic B2.H11 probe. Causal last-token replay and all-query substitution."""

import os
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from forecast import data, e5_panel, exports
from forecast.model import rotate, unpatchify

from . import c8_heads as hd
from . import c8_subspace as sub
from .c8 import require

HEAD = hd.NAMES.index("B2.H11")
LAYER, SL = sub.location(HEAD)
WIDTH = hd.WIDTH
ORIGINS = (34, 84, 134, 184)


def guard(root, out):
    hd.guard(root, out)
    for p in (root / "inputs", root / "fig11", exports.SPLIT.parent / "results/E10/c8/stencil"):
        require(not any(os.path.lexists(p / name) for name in ("STOP", "HOLD")), "Stopped")


def pilots(root, scales, check):
    markers = dict(zip(e5_panel.training(), scales.markers, strict=True))
    for case in exports.cohort("pilot"):
        check()
        run = data.load(root / "inputs", case)
        require(run.marker_sha256 == markers[case], "Wrong pilot export")
        np.testing.assert_array_equal(np.diff(run.frame[-200:]), np.ones(199))
        yield run


def arguments(run, pos, scales, device):
    require(pos in (*ORIGINS, *hd.POSITIONS), "Wrong probe origin")
    values = (
        scales.fields.apply(run.fields[-200:][pos - 7 : pos + 1], 1),
        scales.geometry.apply(run.geometry, 0),
        scales.controls.apply(run.controls, 0),
    )
    return tuple(torch.from_numpy(x[None]).to(device) for x in values)


def filter_values(v, coefficients):
    """All query times. No fictitious values or renormalization for short prefixes."""
    out = v.clone()
    for lag, coeff in enumerate(coefficients, 1):
        if lag >= v.shape[-2]:
            break
        out[..., lag:, :] += float(coeff) * (v[..., :-lag, :] - v[..., lag:, :])
    return out


@contextmanager
def fixed(model, coefficients):
    """Bypass the selected head’s attention result at every query; other heads unchanged."""
    layer = model.blocks[LAYER].time
    stored = {}

    def grab(module, args, result):
        stored[0] = result.chunk(3, -1)[2][..., SL]

    def swap(module, args):
        a = args[0]
        v = filter_values(stored.pop(0), coefficients)
        return (torch.cat((a[..., : SL.start], v, a[..., SL.stop :]), -1),)

    value_hook = layer.qkv.register_forward_hook(grab)
    output_hook = layer.out.register_forward_pre_hook(swap)
    try:
        yield
    finally:
        output_hook.remove()
        value_hook.remove()


def messages(attn, packed, merged):
    """Reconstruct just the chosen newest-query softmax in lag order, in FP64."""
    q, k, v = (s[..., SL].reshape(-1, 8, WIDTH).cpu().double() for s in packed.chunk(3, -1))
    co, si = attn.cos[:8].cpu().double(), attn.sin[:8].cpu().double()
    q = rotate(q[:, -1:], co[-1:], si[-1:])
    logits = (q * rotate(k, co, si)).sum(-1) / np.sqrt(WIDTH)
    weights = logits.softmax(-1).flip(-1).T.numpy()
    lagged = (v[:, :-1].flip(1) - v[:, -1:]).transpose(0, 1).numpy()
    actual = merged[..., -1, SL].reshape(-1, WIDTH).cpu().double().numpy() - v[:, -1].numpy()
    reconstructed = np.einsum("ip,ipd->pd", weights[1:], lagged)
    residual = float(np.linalg.norm(actual - reconstructed) / np.linalg.norm(actual))
    require(residual < 1e-4 and np.isfinite(weights).all(), "Head reconstruction")
    return actual, lagged, weights, v[:, -1].numpy(), residual


def independent_values(model, x):
    """V before any history mixing: the first block's attention retrieves its own value."""
    first, second = model.blocks[:2]
    t = first.time.qkv(first.norms[0](x)).chunk(3, -1)[2]
    x = x + first.time.out(t)
    x = x + first.mlp(first.norms[1](x))
    y = second.norms[0](second.mix(x))
    v = second.time.qkv(y).chunk(3, -1)[2][..., SL]
    return v[0].reshape(x.shape[1], -1, WIDTH).cpu().double().numpy()


@dataclass
class Replay:
    model: torch.nn.Module
    before_mlp: torch.Tensor
    earlier: list
    forecast: np.ndarray
    message: np.ndarray
    lagged: np.ndarray
    attention: np.ndarray
    isolated: np.ndarray
    current: np.ndarray
    reconstruction: float

    def predict(self, replacement):
        # Only the newest token changes. Causality fixes all older time-attention inputs,
        # and all other operations are independent across time. Reuse those inputs only.
        z = self.before_mlp
        diff = torch.as_tensor(replacement - self.message, device=z.device, dtype=z.dtype)
        second = self.model.blocks[LAYER]
        delta = diff @ second.time.out.weight[:, SL].T
        x = z + delta.reshape_as(z)
        x = x + second.mlp(second.norms[1](x))
        for block, old in zip(self.model.blocks[2:], self.earlier, strict=True):
            x = block.mix(x)
            history = torch.cat((old, block.norms[0](x)), dim=1)
            x = x + block.time(history, 1)[:, -1:]
            x = x + block.mlp(block.norms[1](x))
        pred = self.model.decoder(self.model.norm(x[:, -1]))
        return unpatchify(pred)[0].cpu().double().numpy()

    def direct(self, args, replacement):
        change = torch.as_tensor(
            self.message - replacement, dtype=args[0].dtype, device=args[0].device
        )
        with sub.intervene(self.model, HEAD, change):
            return self.model(*args)[0].cpu().double().numpy()


def capture(model, args):
    """Keep the intact forecast and the prefix for repeated latest-query interventions."""
    saved = {}
    refs = []

    def pre(name, module):
        refs.append(module.register_forward_pre_hook(lambda m, a: saved.__setitem__(name, a[0])))

    attn = model.blocks[LAYER].time
    try:
        pre("first", model.blocks[0].norms[0])
        pre("before_mlp", model.blocks[1].norms[1])
        pre("merged", attn.out)
        refs.append(attn.qkv.register_forward_hook(lambda m, a, y: saved.__setitem__("packed", y)))
        for i in range(2, len(model.blocks)):
            pre(i, model.blocks[i].time)
        full = model(*args)[0].cpu().double().numpy()
    finally:
        for ref in refs:
            ref.remove()
    message, lagged, attention, current, error = messages(attn, saved["packed"], saved["merged"])
    single = independent_values(model, saved["first"])
    earlier = [saved[i][:, :-1] for i in range(2, len(model.blocks))]
    return Replay(
        model,
        saved["before_mlp"][:, -1:],
        earlier,
        full,
        message,
        lagged,
        attention,
        single[:-1][::-1] - single[-1],
        current,
        error,
    )
