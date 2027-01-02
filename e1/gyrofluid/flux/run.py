"""Frozen x0/x1 comparison. The clock file is unchanged, only its first interval is used."""

from pathlib import Path

from gyrofluid.inner import run as base

STARTS = (("00194", "radial", 4),)
ARMS = tuple("NIOXYMDB")
PANEL = tuple((*STARTS[0], arm, sub) for sub in (2000, 1000) for arm in ARMS)
name, paths, LIMIT = base.name, base.paths, base.LIMIT


def clocks(job, content):
    if job not in STARTS and job not in PANEL:
        raise ValueError("unapproved flux trial")
    return base.clocks(job, content)[:2]


def outputs(code, samples):
    return base.outputs(code, samples) | {"budget.f64"}


def main():
    return base.launch(Path(__file__).with_name("evolve.cpp"), STARTS, PANEL, clocks, outputs)


if __name__ == "__main__":
    raise SystemExit(main())
