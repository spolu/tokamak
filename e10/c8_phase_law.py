"""E10-C8-P: advect complex fields and score circular errors without unwrapping."""

import argparse
import json
from pathlib import Path

import numpy as np
from forecast import exports

from . import c8_formulas as laws
from . import c8_heads as hd
from . import c8_phase as ph
from .c8 import require

SPEEDS = (-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
RULES = (
    "stationary",
    "physical",
    "reverse",
    "radial",
    "binormal",
    "mean",
    "fluctuation",
    "shifted",
    "stale",
    "previous",
    "full",
    "linear",
)
TESTS = (*RULES, *(f"speed_{v:g}" for v in SPEEDS))
DIFFERENTIAL = (
    "physical",
    "reverse",
    "radial",
    "binormal",
    "mean",
    "fluctuation",
    "shifted",
    "stale",
    "full",
)
IX, IY, IZ = np.indices(hd.GRID)


def unit(z):
    mag = np.abs(z)
    return np.divide(z, mag, out=np.ones_like(z, dtype=complex), where=mag != 0)


def bracket(x, n):
    # Use the first or last *interval* at an edge, not the nearest value.
    left = np.minimum(np.maximum(np.floor(x).astype(int), 0), n - 2)
    return left, x - left


def advect(z, delta, *, linear=False):
    """One backtrace. Arbitrary leading axes on z. Displacements in patch units."""
    nx, ny, nz = hd.GRID
    require(z.shape[-3:] == hd.GRID and delta.shape in ((2, *hd.GRID), (3, *hd.GRID)), "Drift grid")
    ix, fx = bracket(IX - delta[0], nx)
    y = IY - delta[1]
    if len(delta) == 3:
        iz, fz = bracket(IZ - delta[2], nz)
    else:
        iz = IZ
    if linear:
        iy = np.floor(y).astype(int)
        fy = y - iy

        def along(i, k):
            return (1 - fy) * z[..., i, iy % ny, k] + fy * z[..., i, (iy + 1) % ny, k]
    else:
        coeff = np.fft.fft(z, axis=-2).swapaxes(-1, -2) / ny
        angles = 2 * np.pi * y[..., None] * np.fft.fftfreq(ny)
        kernel = np.exp(1j * angles)
        kernel[..., ny // 2] = np.cos(angles[..., ny // 2])

        def along(i, k):
            return np.einsum("...xyzk,xyzk->...xyz", coeff[..., i, k, :], kernel)

    def plane(k):
        return (1 - fx) * along(ix, k) + fx * along(ix + 1, k)

    if len(delta) == 3:
        return (1 - fz) * plane(iz) + fz * plane(iz + 1)
    return plane(iz)


def flows(velocity, full, stale):
    mean = np.broadcast_to(velocity.mean(axis=2, keepdims=True), velocity.shape)
    radial = velocity.copy()
    radial[1] = 0
    return {
        "physical": velocity,
        "reverse": -velocity,
        "radial": radial,
        "binormal": velocity - radial,
        "mean": mean,
        "fluctuation": velocity - mean,
        "shifted": np.roll(velocity, hd.GRID[1] // 2, axis=2),
        "stale": stale,
        "full": full,
    }


def predictions(before, now, velocity, full, stale):
    shifts = flows(velocity, full, stale)
    result = {
        "stationary": now,
        "previous": now * unit(now * before.conj()),
        "linear": advect(now, velocity, linear=True),
    }
    for key, value in shifts.items():
        result[key] = advect(now, value)
    for speed in SPEEDS:
        key = {-1.0: "reverse", 0.0: "stationary", 1.0: "physical"}.get(speed)
        result[f"speed_{speed:g}"] = result[key] if key else advect(now, speed * velocity)
    return np.stack([result[key] for key in TESTS]), shifts


def losses(now, label, pred):
    """Three nonnegative losses; angular error is half the squared chord on the unit circle."""
    target = label * now.conj()
    u = unit(target)
    step = unit(pred * now.conj())
    chord = np.square(np.abs(u - step)) / 2
    return np.stack((np.abs(target) * chord, chord, np.abs(label - pred) ** 2), axis=-4)


def derivative(now, label, shifts):
    gx, gy = laws.gradients(now, 1.0, 1.0)
    gz = np.gradient(now, axis=-1)
    truth = (now.conj() * label).imag
    out = []
    for key in DIFFERENTIAL:
        vec = shifts[key]
        est = -vec[0] * gx - vec[1] * gy
        if len(vec) == 3:
            est -= vec[2] * gz
        tangent = (now.conj() * est).imag
        out.append(np.stack((truth * tangent, tangent**2, truth**2), axis=-4))
    return np.stack(out)


def regions(a):
    return np.stack([a[..., sl, :, :].sum(axis=(-3, -2, -1)) for sl in ph.REGIONS.values()])


def measure(before, now, label, velocity, full, stale):
    pred, shifts = predictions(before, now, velocity, full, stale)
    loss = regions(losses(now, label, pred))
    tangent = regions(derivative(now, label, shifts))
    weight = regions(abs(now) * abs(label))
    zeros = regions((abs(now) * abs(label) == 0).astype(float))
    nonmoving = regions((abs(pred) * abs(now) == 0).astype(float))
    outside = []
    for vec in (velocity, full):
        bad = (IX - vec[0] < 0) | (IX - vec[0] > hd.GRID[0] - 1)
        if len(vec) == 3:
            bad |= (IZ - vec[2] < 0) | (IZ - vec[2] > hd.GRID[2] - 1)
        outside.append(regions(bad))
    return {
        "loss": loss,
        "tangent": tangent,
        "weight": weight,
        "zeros": zeros,
        "undefined": nonmoving,
        "outside": np.stack(outside),
        "step": regions(velocity**2),
        "max_step": abs(velocity).max((1, 2, 3)),
    }


def read(folder, group):
    path = folder / (group + "-scores")
    meta = json.loads((path / "done.json").read_bytes())
    require(
        tuple(meta["tests"]) == TESTS
        and meta["axes"] == ph.PILOT
        and meta["source"] == exports.digest(folder / group / "done.json"),
        "Score contract",
    )
    result = [r for _, _, r in hd.records(path, group, ph.positions(group))]
    return {
        k: np.stack([r[k] for r in result]).reshape(len(hd.cases(group)), -1, *result[0][k].shape)
        for k in result[0]
    }


def selection(train):
    require(train["loss"].shape[:2] == (8, len(hd.POSITIONS)), "Pilot only")
    mse = train["loss"].sum(1)[:, 0, :, 0, 0]
    ratio = mse[:, len(RULES) :] / mse[:, :1]
    require(np.isfinite(ratio).all(), "Undefined pilot ratio")
    return SPEEDS[int(np.argmin(ratio.mean(0)))]


def run(root, folder, group):
    out = folder / (group + "-scores")
    ph.guard(root, out)
    speed = None if group == "pilot" else selection(read(folder, "pilot"))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    info = json.loads((folder / group / "done.json").read_bytes())
    require(
        info["axes"] == ph.PILOT
        and tuple(info["labels"]) == ph.LABELS
        and tuple(info["positions"]) == ph.positions(group),
        "Wrong axes or labels",
    )
    manifest = {}
    for case, p, r in hd.records(folder / group, group, ph.positions(group)):
        ph.guard(root, out)
        name = f"{case.sid}-{p}.npz"
        manifest[name] = hd.persist(out, name, **measure(**r))
        if p == ph.positions(group)[-1]:
            print(case.sid, "scored", flush=True)
    hd.save(
        out,
        group,
        "cpu",
        manifest,
        tests=TESTS,
        source=exports.digest(folder / group / "done.json"),
        axes=ph.PILOT,
        speed=speed,
    )
    if group == "pilot":
        print("pilot speed", selection(read(folder, "pilot")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--group", choices=("pilot", "heads"), required=True)
    run(**vars(parser.parse_args()))
