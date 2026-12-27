"""E10-C8-P: frozen complex coordinates and independently calculated drift displacements."""

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from forecast import exports

from . import c8_formulas as laws
from . import c8_heads as hd
from . import c8_stencil as st
from . import c8_value_fit as fit
from . import c8_values as v
from . import probe
from .c8 import require

POSITIONS = tuple(range(12, 193, 10))
EDITS = (24, 74, 124, 174)
LABELS = ("pair", "equalized", "density", "potential")
REGIONS = {"all": slice(None), "closed": slice(6), "sol": slice(6, None)}
PILOT = "b3ae23a673cd2b9428a70206b776a56003f0075eede8f3abc241379054cde6c3"


def guard(root, out):
    v.guard(root, out)
    for p in (root / "inspect-c8/values", exports.SPLIT.parent / "results/E10/c8/phase"):
        require(not any(os.path.lexists(p / f) for f in ("STOP", "HOLD")), "Stopped")


def positions(group):
    return {"pilot": hd.POSITIONS, "heads": POSITIONS, "edits": EDITS}[group]


def average(x):
    """Average each nonoverlapping physical 2×2×2 patch, preserving leading axes."""
    nx, ny, nz = hd.GRID
    return x.reshape(*x.shape[:-3], nx, 2, ny, 2, nz, 2).mean(axis=(-5, -3, -1))


def center(x):
    return x - x.mean(axis=-2, keepdims=True)


def analytic(x):
    """Real field plus i times the periodic spatial Hilbert transform, zero mean."""
    n = x.shape[-2]
    require(n % 2 == 0, "Even patch count required")
    weights = np.zeros(n)
    weights[1 : n // 2] = 2
    weights[n // 2] = 1
    return np.fft.ifft(np.fft.fft(x, axis=-2) * weights[:, None], axis=-2)


def as_complex(x):
    return x[..., 0] + 1j * x[..., 1]


def as_pair(z):
    return np.stack((z.real, z.imag), axis=-1)


@dataclass
class Axes:
    mapping: np.ndarray
    inverse: np.ndarray
    rms: np.ndarray

    @classmethod
    def load(cls, model, folder):
        require(
            exports.digest(folder / "done.json") == PILOT, "Not the original E10-C8-V pilot basis"
        )
        fitted, stats = fit.fits(folder)
        q = fitted[0]["q"][:, :2]
        gram = stats["gram"].sum(0)[0, v.N :, v.N :]
        rms = np.sqrt(np.diag(q.T @ gram @ q) / (len(hd.POSITIONS) * 8 * hd.PATCHES))
        r = v.project(model)
        return cls(r.T @ q, q.T @ np.linalg.inv(r.T), rms)

    def coordinates(self, x):
        pair = x @ self.mapping
        return center(as_complex(pair).reshape(*x.shape[:-2], *hd.GRID))

    def lift(self, z):
        return as_pair(z).reshape(-1, 2) @ self.inverse


def drift(phi, grid, cov):
    """Contravariant E×B displacement during one observation interval, in patch spacings."""
    x, y = laws.gradients(phi.astype(float), grid.dx, grid.dy)
    z = np.gradient(phi.astype(float), grid.dz, axis=-1)
    beta = probe.DT * grid.factor
    transverse = np.stack((-beta * y / (2 * grid.dx), beta * x / (2 * grid.dy)))
    metric = np.cross(cov, np.stack((x, y, z)), axis=0)
    full = metric * probe.DT / (2 * np.array([grid.dx, grid.dy, grid.dz])[:, None, None, None])
    return average(transverse), average(full)


def geometry(root, item):
    grid = v.Grid.load(root, item)
    with np.load(
        root / "h1/receipts" / item.case.prefix / "core/geometry.npz", allow_pickle=False
    ) as g:
        cov = g["b_i"].astype(float) / (grid.jac * g["bmag"])
    np.testing.assert_allclose(grid.factor, cov[2], rtol=1e-12)
    return grid, cov


def arguments(frame, p, scales, static):
    require(7 <= p < len(frame), "Incomplete observed history")
    x = scales.fields.apply(frame[p - 7 : p + 1], 1)
    return torch.from_numpy(x[None]).to(static[0].device), *static


def conditioning(item, scales, device):
    return tuple(
        torch.from_numpy(a[None]).to(device)
        for a in (scales.geometry.apply(item.geometry, 0), scales.controls.apply(item.controls, 0))
    )


def last(model, args):
    """Read the value of the last token as a diagnostic, stopping before time mixing."""

    class Captured(Exception):
        pass

    values = []

    def save(mod, a, packed):
        out = packed.chunk(3, -1)[2][..., -1, st.SL]
        values.append(out.reshape(hd.PATCHES, st.WIDTH).cpu().double().numpy())
        raise Captured

    hook = model.blocks[st.LAYER].time.qkv.register_forward_hook(save)
    try:
        model(*args)
    except Captured:
        pass
    finally:
        hook.remove()
    require(len(values) == 1, "No endpoint token")
    return values[0]


def signal(model, axes, frame, p, scales, static):
    values = last(model, arguments(frame, p, scales, static))
    z = axes.coordinates(values)
    balanced = as_complex(as_pair(z) / axes.rms)
    density = average(frame[p, :2].astype(float).mean(0) / 1e19)
    phi = average(frame[p, 8].astype(float))
    return np.stack((z, balanced, analytic(density), analytic(phi)))


@torch.inference_mode()
def collect(root, weights, folder, group, device):
    out = folder / group

    def check():
        guard(root, out)

    check()
    model, scales, markers, files = hd.prepare(root, weights, device)
    axes = Axes.load(model, folder.parent / "values/pilot")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    records = {}
    support = positions(group)
    start = time.monotonic()
    runs = (
        st.pilots(root, scales, check)
        if group == "pilot"
        else (item for item, _, _ in hd.histories(root, group, scales, markers, files, check))
    )
    for item in runs:
        check()
        static = conditioning(item, scales, device)
        frame = item.fields[-200:]
        geo = geometry(root, item)
        for p in support:
            check()
            before = signal(model, axes, frame, p - 1, scales, static)
            now = signal(model, axes, frame, p, scales, static)
            velocity, full = drift(frame[p, 8], *geo)
            stale = drift(frame[p - 4, 8], *geo)[0]
            # Diagnostic label only. Its history is never concatenated with either predictor.
            label = signal(model, axes, frame, p + 1, scales, static)
            name = f"{item.case.sid}-{p}.npz"
            records[name] = hd.persist(
                out,
                name,
                before=before,
                now=now,
                label=label,
                velocity=velocity,
                full=full,
                stale=stale,
            )
        print(item.case.sid, group, round(time.monotonic() - start, 1), flush=True)
    check()
    hd.save(
        out,
        group,
        device,
        records,
        axes=PILOT,
        rms=axes.rms.tolist(),
        positions=support,
        labels=LABELS,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--group", choices=("pilot", "heads"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    collect(**vars(parser.parse_args()))
