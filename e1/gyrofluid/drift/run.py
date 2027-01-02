"""One fixed radial start, two numerical timesteps, no outcome-based selection."""

from pathlib import Path

from gyrofluid.inner import run as base

STARTS = (("00194", "radial", 4),)
SCALES = {
    "N": (1, 1, 1),
    "Z": (0, 0, 1),
    "C": (1, 0, 1),
    "S": (0, 1, 1),
    "L": (0.9, 0.9, 1),
    "H": (1.1, 1.1, 1),
    "R": (1, 1, 0.9),
    "T": (1, 1, 1.1),
}
ARMS = tuple(SCALES)
PANEL = tuple((*STARTS[0], arm, sub) for sub in (2000, 1000) for arm in ARMS)
name, paths, LIMIT = base.name, base.paths, base.LIMIT


def clocks(job, content):
    if job not in STARTS and job not in PANEL:
        raise ValueError("unapproved drift test")
    return base.clocks(job, content)[:2]


def outputs(code, samples):
    return base.outputs(code, samples) | {"budget.f64", "flow.f64"}


def main():
    return base.launch(Path(__file__).with_name("evolve.cpp"), STARTS, PANEL, clocks, outputs)


if __name__ == "__main__":
    raise SystemExit(main())
