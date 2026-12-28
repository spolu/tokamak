"""Worker-side full-distribution checks. Only aggregate comparisons leave scratch."""

import itertools
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from trial import STEM, require

from e0 import native


def state(path, frame, time):
    require(path.is_file() and not path.is_symlink(), "missing distribution")
    raw = np.memmap(path, dtype="u1", mode="r")
    h = native.header(raw[:66000].tobytes())
    native.validate(raw, h)
    shape = (36, 24, 16, 12, 8, 48)
    require(
        h.kind in (1, 3)
        and h.dtype == "<f8"
        and (*h.cells, h.components) == shape
        and h.meta["frame"] == frame
        and h.meta["time"] == time
        and h.meta["Git_commit_hash"] == "6362e2a19fa5"
        and h.meta["polyOrder"] == 1
        and h.meta["basisType"] == "gkhybrid",
        "invalid phase-space output",
    )
    grid = h.lower, h.upper, h.meta["basisType"]
    if frame == 505:  # Archived checkpoint can have multiple MPI partitions.
        return grid, None
    offset = h.offset
    if h.kind == 3:
        require(struct.unpack_from("<Q", raw, offset)[0] == 1, "expected single-rank endpoint")
        offset += 8 + (2 * len(h.cells) + 1) * 8
    return grid, np.frombuffer(raw, h.dtype, offset=offset)


def squared(a, b=None):
    # Subtract first: a Gram-matrix difference can cancel small discrepancies.
    size = 1 << 19
    value = 0.0
    for i in range(0, a.size, size):
        x = a[i : i + size]
        if b is not None:
            x = x - b[i : i + size]
        value += float(np.dot(x, x))
    require(np.isfinite(value), "nonfinite distribution")
    return value


def comparisons(home, names, times):
    rows = []
    for species in ("elc", "ion"):
        grid, _ = state(home / f"{species}.bin", 505, times[0])
        outputs = {}
        for name in names:
            key, a = state(home / name / f"{STEM}-{species}_506.gkyl", 506, times[1])
            require(key == grid, "changed phase grid")
            outputs[name] = a
        norms = {name: squared(x) for name, x in outputs.items()}
        require(min(norms.values()) > 0, "empty distribution")

        def pair(names, outputs=outputs, norms=norms, species=species):
            a, b = names
            err = squared(outputs[a], outputs[b])
            return {
                "a": a,
                "b": b,
                "field": species,
                "part": "phase",
                "relative_l2": (err / ((norms[a] + norms[b]) / 2)) ** 0.5,
            }

        with ThreadPoolExecutor(4) as pool:
            rows.extend(pool.map(pair, itertools.combinations(outputs, 2)))
    return rows
