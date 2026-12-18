"""Read an Axial-T patch encoder in physical coordinates. Probe frozen forecasts only."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from forecast.data import FIELDS, GRID, HISTORY, Run, load, origins
from forecast.exports import PIN, cohort, digest
from forecast.model import AxialT
from forecast.stats import Transform

PHI = FIELDS.index("phi")
DT = 2e-6
AMPLITUDE_V = 1.5
OFFSETS = (176, 126, 76, 26)
NULLS = 16
AXES = ("mean", "z", "y", "yz", "x", "xz", "xy", "xyz")
REGIONS = {"interior": slice(1, 12), "sol": slice(12, 35)}
SOURCES = {
    "h1": ("c4378ae4f0aa24855be440a15935a43da58358d1", 25000, "scratch"),
    "warm": ("e638e3e472316656e099bda132ee98d4eafe363e", 3125, "h1-01/25000"),
    "scratch": ("e638e3e472316656e099bda132ee98d4eafe363e", 3125, "scratch"),
}


def directions():
    """Columns are orthogonal unit-norm cube contrasts. z is fastest as in patchify."""
    bits = np.array(list(itertools.product((0, 1), repeat=3)))
    return (-1.0) ** (bits @ bits.T) / np.sqrt(8)


def potential_basis(*axes):
    q = np.zeros((len(FIELDS) * 8, len(axes)))
    q[PHI * 8 : PHI * 8 + 8] = directions()[:, [AXES.index(k) for k in axes]]
    return q


def inspect(weight):
    """Mean squared principal cosine, invariant to sign and rotations in the top plane."""
    _, s, vt = np.linalg.svd(weight, full_matrices=False)
    q = potential_basis("x", "y")
    overlaps = np.linalg.svd(vt[:2] @ q, compute_uv=False) ** 2
    strengths = np.linalg.norm(weight.reshape(len(weight), len(FIELDS), 8) @ directions(), axis=0)
    return {
        "singular_values": s[:4],
        "principal_cos2": overlaps,
        "plane_overlap": float(overlaps.mean()),
        "top_two_fraction": float(np.sum(s[:2] ** 2) / np.sum(s**2)),
        "gain": strengths,
    }


def interventions(weight, initial):
    """Subtract selected trained changes, plus controls with the same per-patch norm."""
    delta = weight - initial
    yield "intact", weight
    for name in ("x", "y", "z", "mean", "xy_pair"):
        q = potential_basis("x", "y") if name == "xy_pair" else potential_basis(name)
        yield name, weight - (delta @ q) @ q.T
    q = potential_basis("x", "y")
    left, r = np.linalg.qr(delta @ q)
    rng = np.random.default_rng(815)
    for i in range(NULLS):
        # Rotate only the direction of the hidden displacement, not its magnitude.
        z = rng.standard_normal(left.shape)
        z -= left @ (left.T @ z)
        v, _ = np.linalg.qr(z)
        yield f"null{i}", weight - (v @ r) @ q.T


def centered(a, axis, spacing):
    return (np.roll(a, -1, axis) - np.roll(a, 1, axis)) / (2 * spacing)


def fluctuations(a):
    return a - a.mean(axis=-2, keepdims=True)


def drive(axis, mode=1):
    """Potential in volts, constant along the other two dimensions."""
    n = GRID[axis]
    factor = np.pi * (1 if axis == 0 else 2) * mode
    shape = [1, 1, 1]
    shape[axis] = n
    return (AMPLITUDE_V * np.sin(factor * (np.arange(n) + 0.5) / n)).reshape(shape)


def split_pair(a, axis):
    """Split an input into pair means and pair contrasts, keeping the same shape."""
    b = np.take(a, np.arange(a.shape[axis]) ^ 1, axis=axis)
    return (a + b) * 0.5, (a - b) * 0.5


@dataclass
class Geometry:
    dx: float
    dy: float
    factor: np.ndarray

    @classmethod
    def from_export(cls, path):
        with np.load(path, allow_pickle=False) as g:
            dx, dy = (np.diff(g[key]) for key in ("x", "y"))
            if not (np.allclose(dx, dx[0]) and np.allclose(dy, dy[0])):
                raise ValueError("Nonuniform probe grid")
            factor = g["b_i"][2].astype("f8") / (g["jacobgeo"].astype("f8") * g["bmag"])
        if not np.isfinite(factor).all():
            raise ValueError("Invalid metric")
        return cls(float(dx[0]), float(dy[0]), factor)

    def tangent(self, forecast, potential, axis, *, parallel_control=False):
        """Transverse advection template only. Discard radial stencil endpoints when scoring."""
        # (delta v^x, delta v^y) = b_z/(JB) (-d_y phi, d_x phi).
        # centered uses roll; radial end cells 0 and 35 are excluded in both regions.
        grad = centered(potential, axis, (self.dx, self.dy)[axis])
        dest = axis if parallel_control else 1 - axis
        df = centered(forecast, dest + 1, (self.dx, self.dy)[dest])
        return fluctuations((2 * axis - 1) * DT * self.factor * grad * df)


def moments(response, template):
    """Sufficient statistics per region and field, accumulated in float64."""
    rows = []
    for area in REGIONS.values():
        u, v = response[:, area], template[:, area]
        rows.append(np.stack([np.sum(t, axis=(1, 2, 3)) for t in (u * v, u * u, v * v)], axis=-1))
    return np.stack(rows)


def sensitivity(terms):
    uv, uu, vv = np.moveaxis(terms, -1, 0)
    if np.any(uu <= 0) or np.any(vv <= 0):
        raise ValueError("Undefined gain or cosine")
    return np.stack((uv / vv, uv / np.sqrt(uu * vv)), axis=-1)


def model_and_identity(name, path, sha):
    if digest(path) != sha:
        raise ValueError("Checkpoint digest mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state["identity"]
    settings = identity["settings"]
    revision, step, init = SOURCES[name]
    if not (
        state["step"] == step
        and identity["revision"] == revision
        and identity["panel"] == "train32"
        and identity["split"] == PIN
        and settings["seed"] == 17
        and settings.get("initialization", "scratch") == init
        and settings["horizon"] == (1 if name == "h1" else 4)
        and identity["history"] == HISTORY
        and tuple(identity["field_order"]) == FIELDS
        and identity["model"] == {"grid": GRID, "width": 192, "heads": 6, "depth": 6}
    ):
        raise ValueError("Unexpected checkpoint contract")
    model = AxialT().eval()
    model.load_state_dict(state["model"], strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid parameters")
    return model, identity


def fresh_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return AxialT().eval()


def transform(identity):
    return {
        k: Transform(**{j: np.asarray(x) for j, x in spec.items()})
        for k, spec in identity["transforms"].items()
    }


def pilot(root: Path, case, identity):
    if case not in cohort("pilot"):
        raise ValueError("Pilot only")
    run = load(root, case)
    if run.marker_sha256 != identity["inputs"][cohort("train32").index(case)]:
        raise ValueError("Marker differs from training")
    return run, Geometry.from_export(root / case.prefix / "core/geometry.npz")


def samples(run: Run, scales, offsets=OFFSETS):
    eligible = origins(run.frame)
    if len(eligible) < max(offsets) or min(offsets) < 1:
        raise ValueError("Too few windows")
    for offset in offsets:
        t = eligible[-offset]
        states = scales["fields"].apply(run.fields[t - 7 : t + 2], 1)
        yield (
            int(run.frame[t]),
            states[:HISTORY],
            scales["geometry"].apply(run.geometry, 0),
            scales["controls"].apply(run.controls, 0),
            states[HISTORY].astype("f8"),
        )
