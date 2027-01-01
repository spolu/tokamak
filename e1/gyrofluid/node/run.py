"""Run the 16 paired autonomous trajectories once. Only the standard library on worker."""

from pathlib import Path

from gyrofluid.inner import run as base

STARTS, LAST, LIMIT = base.STARTS, base.LAST, base.LIMIT
name, paths, outputs, PLANE = base.name, base.paths, base.outputs, base.PLANE
ARMS = ("C", "N")
PANEL = tuple((*start, arm, sub) for sub in (2000, 1000) for start in STARTS for arm in ARMS)


def clocks(job, content):
    if job not in STARTS and job not in PANEL:
        raise ValueError("unapproved continuation")
    return base.clocks(job, content)


def main():
    return base.launch(Path(__file__).with_name("evolve.cpp"), STARTS, PANEL, clocks)


if __name__ == "__main__":
    raise SystemExit(main())
