"""One fixed seven-arm CPU panel. No feedback from reference data."""

import itertools
from pathlib import Path

from gyrofluid.buffer import run as probes
from gyrofluid.inner import run as base

LIMIT, PLANE = base.LIMIT, base.PLANE
name, paths = base.name, base.paths
ARMS = tuple("CTFZORN")
TARGET, PROBES = probes.TARGET, probes.PROBES
STARTS = tuple((sid, "cold", 0) for sid in TARGET) + tuple(PROBES)
PANEL = tuple(
    (*start, arm, sub)
    for sub in (2000, 1000)
    for arm in ARMS
    for start in STARTS
    if sub == 1000 or start not in PROBES or PROBES[start][1] == 1
)


def clocks(job, content):
    t = [float(v) for v in content.splitlines()]
    if (
        job[:3] not in STARTS
        or len(t) != 3
        or t[0] != 0
        or not all(1.98e-6 < high - low < 2.02e-6 for low, high in itertools.pairwise(t))
    ):
        raise ValueError("wrong twist interval")
    return t


def outputs(code, samples):
    # For this short panel keep the full input/output to every saved field
    # solve instead of the two restart states. Never discard a refusal.
    omitted = {"handoff.f64", "final.f64", "potential.f64"}
    return (base.outputs(code, samples) - omitted) | {"fields.f64", "quarters.f64"}


def main():
    for start in PROBES:
        cold = paths((start[0], "cold", 0))[2]
        if paths(start)[2].read_bytes() != cold.read_bytes():
            raise ValueError("off-clock probe")
    return base.launch(Path(__file__).with_name("evolve.cpp"), STARTS, PANEL, clocks, outputs)


if __name__ == "__main__":
    raise SystemExit(main())
