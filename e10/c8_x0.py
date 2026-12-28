"""E10-C8-X0: construct symmetric pressure perturbations on native kinetic data, no updates."""

import ctypes as ct
import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from forecast import exports
from freerun import twins

from e0 import noise, physics
from e0.physics import MASS

from . import c8_boundary as b
from .c8 import require

GRID = (36, 24, 16)
KINETIC = (*GRID, 12, 8, 48)
SPECIES = ("elc", "ion")
CHANNELS = ("M0", "M1", "M2par", "M2perp")
LADDER = (0.10, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
METHODS = {"slope": 5, "exchange": 0}
MIX = ("uniform", "capacity")
RADIAL = np.array([0, 0, 0.5, 1, 1, 1, 1, 1, 1, 0.5] + [0] * 26)
PARALLEL = np.array([0, 0.5] + [1] * 12 + [0.5, 0])
WEIGHT = RADIAL[:, None] * PARALLEL[None, :]
TARGET = (slice(4, 8), slice(2, 14))
SQ8 = np.sqrt(8.0)


def norm(x):
    return np.sqrt(np.sum(np.square(x, dtype=float)))


def rel(delta, base):
    require(norm(base) > 0, "Empty reference")
    return float(norm(delta) / norm(base))


def guard(root, folder, *others):
    b.guard(
        root,
        folder,
        folder / "inputs",
        folder / "build",
        folder / "seeds",
        *(folder / "inputs" / s for s in b.SIGNS),
        *others,
    )


def verified(folder, side, state, name):
    p = folder / "inputs" / side / (name + ".gkyl")
    require(not p.is_symlink(), "Symlink")
    leaf = f"gkeyll_tcv_miller_scan_{state['sid']}-{name}"
    if name in SPECIES:
        leaf += "_505"
    spec = state["members"][leaf + ".gkyl"]
    exports.verify_file(p, spec)
    payload = p.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == spec["sha256"], "Input changed")
    return payload


@dataclass
class Origin:
    side: str
    archive: np.ndarray
    clock: np.ndarray
    state: dict
    grid: object
    jac: np.ndarray
    mag: np.ndarray
    response: np.ndarray

    @classmethod
    def load(cls, root, folder, side):
        guard(root, folder)
        state, clock, grid, geo, archive = b.materials(root, side)
        require(state["solver"] == twins.REVISION, "Wrong solver")
        # B loads the drift field B only. Native M2perp requires B at corners.
        (case,) = [c for c in exports.cohort("validation") if c.sid == state["sid"]]
        ref = root / "h1/receipts" / case.prefix
        marker = b.pinned(ref / exports.MARKER, state["row"]["marker"])
        exports.verify_file(ref / "core/geometry.npz", marker["objects"]["core/geometry.npz"])
        with np.load(ref / "core/geometry.npz", allow_pickle=False) as g:
            geo["bmag_corn"] = g["bmag_corn"]
        jac, mag = [
            twins.decode(verified(folder, side, state, key))[1] for key in ("jacobgeo", "bmag_corn")
        ]
        for a, key in ((jac, "jacobgeo"), (mag, "bmag_corn")):
            require(a.shape == (*GRID, 8) and (a @ physics.CORNERS > 0).all(), "Bad geometry")
            np.testing.assert_array_equal((a[..., 0] / SQ8).astype("<f4"), geo[key].astype("<f4"))
        # An increment of one in the configuration-constant μ moment, before
        # geometry multiplication, gives this physical pressure polynomial.
        response = physics.weak_divide(mag / SQ8, jac)
        require((response[..., 0] > 0).all(), "Wrong conversion sign")
        return cls(side, archive, clock, state, grid, jac, mag, response)

    def species(self, folder, name):
        raw = verified(folder, self.side, self.state, name)
        header, f = twins.decode(raw)
        noise.check_frame(header, 505, self.clock[0], twins.REVISION[:12], True)
        require(f.shape == KINETIC, "Not the native distribution")
        vel, vmap = twins.decode(verified(folder, self.side, self.state, name + "_mapc2p_vel"))
        require(
            (vel.lower, vel.upper) == (header.lower[3:], header.upper[3:])
            and vmap.shape == (12, 8, 4),
            "Velocity-map mismatch",
        )
        np.testing.assert_array_equal(np.diff(vmap[..., :2], axis=1), 0)
        np.testing.assert_array_equal(np.diff(vmap[..., 2:], axis=0), 0)
        require(
            (np.diff(vmap[..., 2], axis=1) > 0).all() and (vmap[..., 3] > 0).all(), "Velocity order"
        )
        dv = tuple(
            np.linspace(a, b, n + 1)[1] - a
            for a, b, n in zip(vel.lower, vel.upper, vel.cells, strict=True)
        )
        return Particle(self, name, raw, header, f, vmap, dv)


@dataclass
class Particle:
    origin: Origin
    sp: str
    raw: bytes
    header: object
    f: np.ndarray
    vmap: np.ndarray
    dv: tuple

    @property
    def mass(self):
        return MASS[self.sp]

    @property
    def archive(self):
        return self.origin.archive[SPECIES.index(self.sp) : 8 : 2]

    @property
    def pressure(self):
        return self.archive[3, ..., 0] * (self.mass / (2 * SQ8))

    def moment(self, f):
        values = physics.moments(f, self.vmap, self.dv, self.origin.mag, self.origin.jac, self.mass)
        return np.stack([values[k] for k in CHANNELS])


class Kernels:
    """Independent native evaluator. No application, field solve or time evolution."""

    def __init__(self, path):
        self.lib = ct.CDLL(str(path.resolve()))
        a = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS,ALIGNED")
        self.lib.x0_moments.argtypes = [
            ct.c_size_t,
            a,
            a,
            a,
            ct.c_double,
            ct.c_double,
            ct.c_double,
            a,
        ]
        self.lib.x0_minimum.argtypes = [ct.c_size_t, a, a]
        self.lib.x0_moments.restype = self.lib.x0_minimum.restype = None

    def minimum(self, f):
        require(f.shape[-1] == 48, "Basis")
        result = np.empty(f.shape[:-1])
        self.lib.x0_minimum(result.size, np.require(f, requirements=("C", "A")), result)
        require(np.isfinite(result).all(), "Invalid polynomial")
        return result

    def moments(self, p, f):
        require(
            f.shape == KINETIC and p.vmap.shape == (12, 8, 4) and p.origin.mag.shape == (*GRID, 8),
            "Wrong kernel shape",
        )
        out = np.empty((*GRID, 6, 8))
        arrays = (np.require(a, requirements=("C", "A")) for a in (f, p.vmap, p.origin.mag))
        self.lib.x0_moments(int(np.prod(GRID)), *arrays, p.mass, *p.dv, out)
        require(np.isfinite(out).all(), "Nonfinite native moment")
        raw = np.moveaxis(out, -2, 0)
        # Native outputs carry J. Q1 multiplication is diagonal in 2-point
        # Gauss coordinates. Compare the raw charge input as well as M0/J.
        physical = ((raw @ physics.GAUSS) / (p.origin.jac @ physics.GAUSS)) @ physics.GAUSS.T
        return raw, physical


def coefficients():
    """Power coefficients in v∥ at the 16 corners of the four multilinear axes."""
    matrix = np.zeros((3, 16, 48))
    for i, (x, y, z, m) in enumerate(itertools.product((-np.sqrt(3), np.sqrt(3)), repeat=4)):
        base = np.array([1, x, y, z, x * y, x * z, y * z, x * y * z]) / np.sqrt(32)
        for multiplier, ids0, ids1, ids2 in (
            (
                1,
                [0, 1, 2, 3, 6, 7, 8, 16],
                [4, 9, 10, 11, 17, 18, 19, 26],
                [32, 33, 34, 35, 37, 38, 39, 43],
            ),
            (
                m,
                [5, 12, 13, 14, 20, 21, 22, 27],
                [15, 23, 24, 25, 28, 29, 30, 31],
                [36, 40, 41, 42, 44, 45, 46, 47],
            ),
        ):
            matrix[0, i, ids0] = base * multiplier
            matrix[1, i, ids1] = base * multiplier * np.sqrt(3)
            matrix[0, i, ids2] = -base * multiplier * np.sqrt(5) / 2
            matrix[2, i, ids2] = base * multiplier * 1.5 * np.sqrt(5)
    return matrix.reshape(48, 48)


def minimum(f):
    matrix = coefficients()
    blocks = f.reshape(-1, 48)
    result = np.empty(len(blocks))
    for start in range(0, len(blocks), 8192):
        sl = slice(start, start + 8192)
        constant, linear, quad = (blocks[sl] @ matrix.T).reshape(-1, 3, 16).transpose(1, 0, 2)
        vertex = abs(linear) < 2 * quad
        gain = np.divide(linear**2, 4 * quad, where=vertex, out=np.zeros_like(linear))
        result[sl] = np.where(vertex, constant - gain, constant + quad - abs(linear)).min(1)
    return result.reshape(f.shape[:-1])


def directions(margin, method):
    """Maximal symmetric response for a pure slope or a zero-sum constant-mode exchange."""
    if method == "slope":
        return margin * np.sqrt(32 / 3)
    require(method == "exchange", "Unknown μ construction")
    limit = margin * np.sqrt(32)
    # Spend half the capacity on each side of the capacity-weighted median.
    # The crossing cell supplies the residual. This maximizes the first μ moment.
    cum = np.cumsum(limit, axis=-1)
    pivot = (cum >= 0.5 * cum[..., -1:]).argmax(-1)
    j = np.arange(limit.shape[-1])
    direction = limit * np.sign(j - pivot[..., None])
    np.put_along_axis(direction, pivot[..., None], -direction.sum(-1, keepdims=True), axis=-1)
    require((abs(direction) <= limit + 1e-13 * cum[..., -1:]).all(), "Exchange capacity")
    return direction


def allowance(p, kernels):
    low = minimum(p.f)
    actual = kernels.minimum(p.f)
    l1 = np.abs(p.f).sum(-1)
    require((abs(low - actual) <= 1e-12 * l1).all(), "Independent polynomial check")
    margin = 0.8 * np.maximum(np.minimum(low, actual) - 1e-12 * l1, 0)
    return margin, actual


def capacity(p, direction, method):
    col = 3 if method == "slope" else 2
    vol = np.pi / 2 * p.dv[0] * p.dv[1] / p.mass
    raw = np.sqrt(2) * vol * (direction * p.vmap[..., col]).sum((-2, -1))
    change = raw * p.origin.response[..., 0] / SQ8
    require((change >= 0).all(), "Negative capacity")
    return change


def target(pressure, response, jac, available, mix):
    """Mean pressure change of unit amplitude, preserving DG energy at each z."""
    mean = available.mean(1, keepdims=True)
    require(mix in MIX, "Unknown ring policy")
    distribution = np.ones_like(available)
    if mix == "capacity":
        np.divide(available, mean, out=distribution, where=mean > 0)
    ratio = (response * jac).sum(-1) / (SQ8 * response[..., 0])
    weights = (distribution * ratio).mean(1) * RADIAL[:, None]
    profile = pressure.mean(1)
    c = (weights * profile).sum(0) / weights.sum(0)
    delta = (WEIGHT * (profile - c))[:, None, :] * distribution
    active = delta != 0
    require(active.any(), "Null target")
    limit = float(np.min(available[active] / abs(delta[active])))
    require(np.max(abs((ratio * delta).sum((0, 1)))) < 1e-11 * norm(ratio * delta), "Energy target")
    return delta, limit


def choose(rows):
    require(
        len(rows) == 16
        and len({(x["side"], x["species"], x["method"], x["mix"]) for x in rows}) == 16,
        "Incomplete capacity panel",
    )
    for amp, mix, method in itertools.product(LADDER, MIX, METHODS):
        limits = [x["limit"] for x in rows if x["method"] == method and x["mix"] == mix]
        if len(limits) == 4 and min(limits) >= amp:
            return {"amplitude": amp, "mix": mix, "method": method}
    return None


def prepare(root, folder, out):
    guard(root, folder, out)
    kernels = Kernels(folder / "build/native.dylib")
    rows = []
    for side in b.SIGNS:
        origin = Origin.load(root, folder, side)
        for sp in SPECIES:
            guard(root, folder, out)
            p = origin.species(folder, sp)
            baseline = p.moment(p.f)
            _, native = kernels.moments(p, p.f)
            err = max(rel(x - y, y) for x, y in zip(baseline, p.archive, strict=True))
            match = max(rel(x - y, y) for x, y in zip(native[:4], baseline, strict=True))
            require(err < 1e-6 and match < 1e-11, "Unverified native moments")
            margin, low = allowance(p, kernels)
            for method in METHODS:
                direction = directions(margin, method)
                avail = capacity(p, direction, method)
                for mix in MIX:
                    _, limit = target(p.pressure, origin.response, origin.jac, avail, mix)
                    rows.append(
                        {
                            "side": side,
                            "species": sp,
                            "method": method,
                            "mix": mix,
                            "limit": limit,
                            "negative_min": int((low < 0).sum()),
                            "no_margin": int((margin == 0).sum()),
                            "nonpositive_mean": int((p.f[..., 0] <= 0).sum()),
                            "archive_error": err,
                            "kernel_error": match,
                        }
                    )
                    print(side, sp, method, mix, limit, flush=True)
            del p
    choice = choose(rows)
    guard(root, folder, out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    b.dump(out, "capacity", rows)
    b.src.write_json(
        out, "choice.json", {"choice": choice, "capacities": exports.digest(out / "capacity.csv")}
    )
    print(choice)


def read_choice(path):
    import csv

    cfg = json.loads((path / "choice.json").read_bytes())
    require(cfg["capacities"] == exports.digest(path / "capacity.csv"), "Changed feasibility")
    with (path / "capacity.csv").open() as f:
        rows = [{**r, "limit": float(r["limit"])} for r in csv.DictReader(f)]
    require(cfg["choice"] == choose(rows) and cfg["choice"] is not None, "No feasible amplitude")
    return cfg["choice"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "out"):
        parser.add_argument(key, type=Path)
    prepare(**vars(parser.parse_args()))
