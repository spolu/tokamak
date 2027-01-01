"""One B/P panel. Only Python's standard library is needed on the worker."""

import itertools
from pathlib import Path

from gyrofluid.inner import run as previous

LIMIT, PLANE = previous.LIMIT, previous.PLANE
name, paths = previous.name, previous.paths

TARGET = {"00194": 11, "00222": 7}
PROBES = {
    (sid, f"k{k}_{scale}_{sign}", 0): (k, scale, sign)
    for sid, peak in TARGET.items()
    for k in (4, peak)
    for scale in (1, 2)
    for sign in ("plus", "minus")
}
STARTS = (*previous.STARTS, *PROBES)
MAIN = tuple((*start, "B", sub) for sub in (2000, 1000) for start in previous.STARTS)
PAIRS = tuple(
    (*start, "P", sub)
    for sub in (2000, 1000)
    for start, (_, factor, _) in PROBES.items()
    if sub == 1000 or factor == 1
)
PANEL = (*MAIN, *PAIRS)


def last(job):
    if job[:3] not in STARTS:
        raise ValueError("unapproved start")
    return 3 if job[:3] in PROBES else previous.LAST


def clocks(job, content):
    if job[:3] not in PROBES:
        return previous.clocks(job, content)
    t = [float(v) for v in content.splitlines()]
    if (
        len(t) != 4
        or t[0] != 0
        or not all(1.98e-6 < high - low < 2.02e-6 for low, high in itertools.pairwise(t))
    ):
        raise ValueError("wrong probe timing")
    return t


def main():
    for start in PROBES:
        origin = paths((start[0], "cold", 0))[2].read_bytes().splitlines(keepends=True)
        if paths(start)[2].read_bytes() != b"".join(origin[:4]):
            raise ValueError("probe not paired to cold clocks")
    return previous.launch(Path(__file__).with_name("evolve.cpp"), STARTS, PANEL, clocks)


if __name__ == "__main__":
    raise SystemExit(main())
