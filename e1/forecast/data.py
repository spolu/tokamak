"""Native, unmasked moment9 trajectories. Indices represent windows; frames are stored once."""

import json
from dataclasses import dataclass

import numpy as np

from .exports import Case, verify

HISTORY = 8
GRID = (36, 24, 16)
REVISIONS = ("75c25360e3de", "6362e2a19fa5")
MOMENTS = {"M0": "m^-3", "M1": "m^-2 s^-1", "M2par": "m^-1 s^-2", "M2perp": "m^-1 s^-2"}
UNITS = {f"{s}_{k}": unit for k, unit in MOMENTS.items() for s in ("elc", "ion")}
FIELDS = (*UNITS, "phi")
STATIC = {"jacobgeo": 1, "bmag": 1, "b_i": 3, "gij": 6}
CONTROLS = ("kappa", "delta", "power_MW")


@dataclass(frozen=True)
class Run:
    case: Case
    frame: np.ndarray
    time_s: np.ndarray
    revision: np.ndarray
    fields: np.ndarray  # T,C,X,Y,Z float32
    geometry: np.ndarray  # 11,X,Y,Z
    marker_sha256: str

    @property
    def controls(self):
        return np.array([self.case.kappa, self.case.delta, self.case.power], dtype=np.float64)


def origins(frame, horizon=1, *, history=HISTORY):
    """Row offsets of the last true frame. Include revision switches, never cross gaps."""
    ids = np.asarray(frame)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids[1:] <= ids[:-1])
        or not isinstance(horizon, int)
        or horizon < 1
        or type(history) is not int
        or history < 1
    ):
        raise ValueError("Invalid frame IDs, history or horizon")
    span = history + horizon - 1
    return np.flatnonzero(ids[span:] - ids[:-span] == span) + history - 1


def columns(core, extra):
    fields, units = core["fields"], core["units"]
    if len(fields) != 9 or len(units) != 9 or len(set(fields)) != 9 or "phi" not in fields:
        raise ValueError("Missing or duplicate core channel")
    phi = fields.index("phi")
    if units[phi] != "V":
        raise ValueError("Bad potential unit")
    labels = extra["fields_component_units"]
    if any(field in FIELDS for field, _ in extra["missing"]):
        raise ValueError("Incomplete moment time series")
    positions = []
    for field, unit in UNITS.items():
        found = [i for i, row in enumerate(labels) if row[0] == field]
        if len(found) != 1 or tuple(labels[found[0]]) != (field, 0, unit):
            raise ValueError("Missing, ambiguous or mislabeled channel: " + field)
        positions.append(found[0])
    return positions, phi


def clock(core, extra):
    keys = ("frame", "time_s", "revision")
    if any(core[k] != extra[k] for k in keys):
        raise ValueError("Core/extended clock mismatch")
    frame, time, revision = (np.asarray(core[k]) for k in keys)
    if (
        not len(origins(frame))
        or time.shape != frame.shape
        or time.dtype.kind != "f"
        or revision.shape != frame.shape
        or not set(revision) <= set(REVISIONS)
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
        or np.any(abs(time - 2e-6 * frame) > 1e-7)
    ):
        raise ValueError("Bad clock, revision or no eligible targets")
    return frame, time, revision


def geometry(path):
    with np.load(path, allow_pickle=False) as g:
        for axis, n in zip("xyz", GRID, strict=True):
            edges = g[axis]
            if (
                edges.shape != (n + 1,)
                or not np.isfinite(edges).all()
                or np.any(np.diff(edges) <= 0)
            ):
                raise ValueError("Bad grid edges")
        parts = []
        for field, n in STATIC.items():
            a = g[field]
            shape = GRID if n == 1 else (n, *GRID)
            if a.shape != shape or a.dtype != np.dtype("<f4") or not np.isfinite(a).all():
                raise ValueError("Bad geometry: " + field)
            parts.append(a.reshape(n, *GRID))
        return np.concatenate(parts)


def assemble(core, extended, a, b):
    moment, phi = columns(a, b)
    count = len(a["frame"])
    for data, channels in ((core, len(a["fields"])), (extended, len(b["fields_component_units"]))):
        if data.dtype != np.dtype("<f4") or data.shape != (count, channels, *GRID):
            raise ValueError("Bad field shape or dtype")
    state = np.empty((count, len(FIELDS), *GRID), dtype=np.float32)
    for start in range(0, count, 16):
        rows = slice(start, start + 16)
        state[rows, :8] = extended[rows][:, moment]
        state[rows, 8] = core[rows, phi]
        if not np.isfinite(state[rows]).all():
            raise ValueError("Nonfinite native state")
    return state


def load(root, case):
    marker = verify(root, case)
    folder = root / case.prefix
    a, b = (json.loads((folder / k / "index.json").read_bytes()) for k in ("core", "extended"))
    frame, time, revision = clock(a, b)
    if a["controls"] != dict(zip(CONTROLS, (case.kappa, case.delta, case.power), strict=True)):
        raise ValueError("Controls disagree with frozen manifest")
    geo = geometry(folder / "core/geometry.npz")
    core, extra = (
        np.load(folder / k / "fields.npy", mmap_mode="r", allow_pickle=False)
        for k in ("core", "extended")
    )
    return Run(case, frame, time, revision, assemble(core, extra, a, b), geo, marker)
