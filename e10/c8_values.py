"""E10-C8-V: physical variables, exact value-path accounting, frozen head interventions."""

import os
from dataclasses import dataclass

import numpy as np
import torch
from forecast import data, exports

from e0.omega import POLARIZATION
from e0.physics import EV

from . import c8_formulas as laws
from . import c8_heads as hd
from . import c8_kinetic as kn
from . import c8_stencil as st
from . import c8_subspace as sub
from .c8 import require

POSITIONS = (28, 78, 128, 178)
PATHS = ("encoder", "static", "space1", "time1", "mlp1", "space2", "scale")
TARGETS = ("fluctuation", "change")
RANKS = (1, 4, 8, 16)
RAW = ("common", "imbalance", *data.FIELDS[2:])
DRIFT = tuple("adv_" + f for f in data.FIELDS[:8])
WRONG = tuple("wrong_" + f for f in data.FIELDS[:8])
GRAD = ("dn_dx", "dn_dy", "Ex", "Ey", "vx", "vy", "polarization", "dz_M1e", "dz_M1i")
ANISO = ("anisotropy_e", "anisotropy_i")
FIELDS = (*RAW, *GRAD, *ANISO, *DRIFT, *WRONG)
PHYS = FIELDS[: -len(WRONG)]
VIEWS = {
    "common": ("common",),
    "charge": ("imbalance",),
    "phi": ("phi",),
    "electric": ("phi", "imbalance", "Ex", "Ey", "vx", "vy", "polarization"),
    "flow": RAW[2:4],
    "second": RAW[4:8],
    "raw": RAW,
    "gradients": GRAD,
    "drift": DRIFT,
    "wrong": WRONG,
    "raw_grad": (*RAW, *GRAD, *ANISO),
    "raw_drift": (*RAW, *DRIFT),
    "raw_wrong": (*RAW, *WRONG),
    "all": PHYS,
}
INTERVENTIONS = ("common", "charge", "phi", "charge_phi", "M1e", "M1i", "M2par", "M2perp", "all")
N = 8 * len(FIELDS)
Y = np.arange(N, N + st.WIDTH)


def guard(root, out):
    st.guard(root, out)
    p = exports.SPLIT.parent / "results/E10/c8/values"
    require(not any(os.path.lexists(p / k) for k in ("STOP", "HOLD")), "Stopped")


def columns(names):
    return np.concatenate([np.arange(8) + 8 * FIELDS.index(n) for n in names])


def arguments(item, p, scales, device):
    require(p in (*POSITIONS, *hd.POSITIONS), "Wrong value probe support")
    return tuple(
        torch.from_numpy(a[None]).to(device)
        for a in (
            scales.fields.apply(item.fields[-200:][p - 7 : p + 1], 1),
            scales.geometry.apply(item.geometry, 0),
            scales.controls.apply(item.controls, 0),
        )
    )


@dataclass
class Grid:
    dx: float
    dy: float
    dz: float
    jac: np.ndarray
    factor: np.ndarray
    metric: np.ndarray

    @classmethod
    def load(cls, root, item):
        with np.load(
            root / "h1/receipts" / item.case.prefix / "core/geometry.npz", allow_pickle=False
        ) as g:
            steps = [np.diff(g[k]) for k in "xyz"]
            for step in steps:
                np.testing.assert_allclose(step, step[0])
            jac = g["jacobgeo"].astype(float)
            b = g["bmag"].astype(float)
            require(np.all(b > 0) and np.all(jac > 0), "Invalid geometry")
            return cls(
                *(float(step[0]) for step in steps),
                jac,
                g["b_i"][2] / (jac * b),
                g["gij"][[0, 1, 3]].astype(float),
            )


def physical(states, geo):
    """Inputs only. Reference units keep degree-two terms numerically well conditioned."""
    a = states.astype(np.float64)
    v = np.array([1e6, 1e4]).reshape(1, 2, 1, 1, 1)
    n, m, par, perp = np.split(a[:, :8] / 1e19, 4, axis=1)
    m = m / v
    par, perp = par / v**2, perp / v**2
    avg = n.mean(1)
    diff = n[:, 1] - n[:, 0]
    phi = a[:, 8]
    dx, dy = geo.dx, geo.dy
    nx, ny = laws.gradients(avg, dx, dy)
    px, py = laws.gradients(phi, dx, dy)
    vx, vy = -geo.factor * py, geo.factor * px
    xx, xy, yy = geo.metric
    fx = geo.jac * (xx * px + xy * py)
    fy = geo.jac * (xy * px + yy * py)
    polar = (
        -POLARIZATION
        / (EV * 1e19)
        * (
            np.gradient(fx, dx, axis=-3)
            + (np.roll(fy, -1, axis=-2) - np.roll(fy, 1, axis=-2)) / (2 * dy)
        )
        / geo.jac
    )
    dzm = np.gradient(m, geo.dz, axis=-1)
    anisotropy = n * (par - perp * 0.5) - m**2
    moments = np.concatenate((n, m, par, perp), axis=1)
    gx, gy = laws.gradients(moments, dx, dy)
    advection = -2e-6 * (vx[:, None] * gx + vy[:, None] * gy)
    wrong = 2e-6 * geo.factor * (px[:, None] * gx + py[:, None] * gy)
    result = np.concatenate(
        (
            np.stack((avg, diff), 1),
            moments[:, 2:],
            phi[:, None],
            np.stack((nx, ny, -px, -py, vx, vy, polar), 1),
            dzm,
            anisotropy,
            advection,
            wrong,
        ),
        axis=1,
    )
    require(
        result.shape == (len(a), len(FIELDS), *data.GRID) and np.isfinite(result).all(),
        "Physical features",
    )
    return np.stack([kn.patch(x) for x in result])


def ordered(tape):
    """Restore all eight observed value tokens, newest first."""
    return np.concatenate([tape.current[None], tape.lagged + tape.current])


def project(model):
    return np.linalg.qr(sub.projection(model, st.HEAD))[1]


def capture(model, args):
    """Snapshot just the residuals needed for newest and preceding V, before layer norm."""
    saved, refs = {}, []

    def save(key, tensor):
        if key not in saved:
            saved[key] = tensor[0, -2:].reshape(2, hd.PATCHES, -1).cpu().double().numpy()

    def pre(name, mod):
        refs.append(mod.register_forward_pre_hook(lambda m, a: save(name, a[0])))

    first, second = model.blocks[:2]
    try:
        pre("input", first.mix)
        pre("space", first.norms[0])
        pre("time", first.norms[1])
        pre("mlp", second.mix)
        pre("final", second.norms[0])
        tape = st.capture(model, args)
    finally:
        for h in refs:
            h.remove()
    return tape, saved


def path_terms(model, args, tape, saved, r):
    """Exact signed accounting, including a separate shared layer-normalization term."""
    layer = model.blocks[st.LAYER]
    norm = layer.norms[0]
    w = layer.time.qkv.weight.chunk(3, 0)[2][st.SL].cpu().double().numpy()
    m = (r @ w) * norm.weight.cpu().double().numpy()
    m -= m.mean(1, keepdims=True)
    z = saved["final"]
    inv = 1 / np.sqrt(np.var(z, axis=-1, keepdims=True) + norm.eps)
    x = np.stack([kn.patch(v) for v in args[0][0, -2:].cpu().double().numpy()])
    encoder = x @ (m @ model.encoder.weight.cpu().double().numpy()).T
    raw, space, time, mlp, final = (
        saved[k] @ m.T for k in ("input", "space", "time", "mlp", "final")
    )
    pieces = np.stack((encoder, raw - encoder, space - raw, time - space, mlp - time, final - mlp))
    scale = inv[1].reshape(*hd.GRID, 1).mean(1, keepdims=True)
    scale = np.broadcast_to(scale, (*hd.GRID, 1)).reshape(-1, 1)
    centered = [kn.center(y[1]) * scale for y in pieces]
    centered.append(kn.center(final[1] * (inv[1] - scale)))
    changes = list((pieces[:, 1] - pieces[:, 0]) * inv.mean(0))
    changes.append(final.mean(0) * (inv[1] - inv[0]))
    results = []
    for terms, truth in ((centered, kn.center(tape.current)), (changes, -tape.lagged[0])):
        stacked = np.stack(terms)
        target = truth @ r.T
        error = np.square(stacked.sum(0) - target).sum()
        size = np.square(target).sum()
        require(error < size * 1e-6, "Residual decomposition failed")
        results.append(
            np.r_[
                size, error, np.einsum("ipd,pd->i", stacked, target), np.square(stacked).sum((1, 2))
            ]
        )
    return np.stack(results)


def changed(history, kind, scales):
    require(kind in INTERVENTIONS, "Unknown phase intervention")
    raw = history.astype(float)
    d = np.roll(raw, 12, axis=-2) - raw
    edit = np.zeros_like(d)
    if kind == "common":
        edit[:, :2] = d[:, :2].mean(1, keepdims=True)
    if kind in ("charge", "charge_phi"):
        edit[:, 0] = (d[:, 0] - d[:, 1]) * 0.5
        edit[:, 1] = -edit[:, 0]
    if kind in ("phi", "charge_phi"):
        edit[:, 8] = d[:, 8]
    for name, col in [
        ("M1e", 2),
        ("M1i", 3),
        ("M2par", slice(4, 6)),
        ("M2perp", slice(6, 8)),
        ("all", slice(9)),
    ]:
        if kind == name:
            edit[:, col] = d[:, col]
    return scales.fields.apply(raw + edit, 1)


def alternate(model, args, history, kind, scales):
    """Stop before attention: this intervention never uses the changed K or Q."""
    x = torch.from_numpy(changed(history, kind, scales)[None]).to(args[0].device)
    result = []

    class Captured(Exception):
        pass

    def grab(mod, a, z):
        v = z.chunk(3, -1)[2][..., st.SL].reshape(hd.PATCHES, 8, st.WIDTH)
        result.append(v.flip(1).transpose(0, 1).cpu().double().numpy())
        raise Captured

    hook = model.blocks[st.LAYER].time.qkv.register_forward_hook(grab)
    try:
        model(x, args[1], args[2])
    except Captured:
        pass
    finally:
        hook.remove()
    require(len(result) == 1, "No changed values captured")
    return result[0]
