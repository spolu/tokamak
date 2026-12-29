"""Uniform TCV shaping coordinates. No external field lookup, holdout loading or fitting."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from functools import cache

from forecast import exports

TRAIN = "557b7c45d5773878e8c7fb674d523ca233a632df6c64a2bd11aef14facd5b074"
MISSING = {"00054", "00111", "00179", "00241"}

KAPPAS = tuple(i / 20 for i in range(22, 37))
DELTAS = tuple(3 * i / 40 for i in range(-8, 9))
POWERS = (0.1, 0.5, 1.0, 5.0)
EXPECTED = {"pilot": 220, "unavailable": 4, "validation": 16, "test": 16, "new": 764}


@dataclass(frozen=True)
class Point:
    ix: int
    iy: int
    ip: int
    kind: str
    original: str | None

    @property
    def shape(self):
        return f"s{17 * self.ix + self.iy:03d}"

    @property
    def sid(self):
        return f"d{(17 * self.ix + self.iy) * 4 + self.ip:04d}"

    @property
    def controls(self):
        return (KAPPAS[self.ix], DELTAS[self.iy], POWERS[self.ip])


@cache
def grid():
    # The split is a public coordinate table. Test labels never become data locations.
    if exports.digest(exports.SPLIT) != exports.PIN:
        raise ValueError("Changed public coordinates")
    by_coords = {}
    for r in json.loads(exports.SPLIT.read_bytes())["runs"]:
        sid = r["id"]
        kind = {"select": "validation", "test": "test", "fit": "pilot"}[r["geometry_role"]]
        if sid in MISSING:
            if kind != "pilot":
                raise ValueError("Source assignment")
            kind = "unavailable"
        coord = r["kappa"], r["delta"], r["power_MW"]
        if coord in by_coords:
            raise ValueError("Duplicate original point")
        by_coords[coord] = kind, sid
    points = tuple(
        Point(i, j, u, *by_coords.get((k, d, p), ("new", None)))
        for i, k in enumerate(KAPPAS)
        for j, d in enumerate(DELTAS)
        for u, p in enumerate(POWERS)
    )
    if (
        len(by_coords) != 256
        or len({c.sid for c in points}) != 1020
        or len({c.controls for c in points}) != 1020
        or Counter(c.kind for c in points) != EXPECTED
    ):
        raise ValueError("Grid coverage")
    ids = "".join(f"{p.original}\n" for p in points if p.kind == "pilot")
    if hashlib.sha256(ids.encode()).hexdigest() != TRAIN:
        raise ValueError("Pilot order")
    return points


def shapes():
    return grid()[2::4]  # 1 MW control, not a time step.


def pending():
    return tuple(c for c in grid() if c.kind != "pilot")
