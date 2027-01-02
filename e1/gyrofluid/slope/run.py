"""One fixed radial start, two numerical timesteps, no outcome-based selection."""

from pathlib import Path

from gyrofluid.inner import run as base

STARTS = (("00194", "radial", 4),)
# Slot indices in the 60-term ledger; corrections apply only to y-odd rates.
CUTS = {
    "N": (),
    "A": (25, 49),
    "D": (24, 48),
    "I": (8,),
    "O": (16,),
    "V": (35, 43),
    "X": (13, 21),
    "Y": (29,),
    "Z": (45,),
}
ARMS = tuple(CUTS)
PANEL = tuple((*STARTS[0], arm, sub) for sub in (2000, 1000) for arm in ARMS)
name, paths, LIMIT = base.name, base.paths, base.LIMIT


def clocks(job, content):
    if job not in STARTS and job not in PANEL:
        raise ValueError("unapproved slope test")
    return base.clocks(job, content)[:2]


def outputs(code, samples):
    return base.outputs(code, samples) | {"slope.f64"}


def main():
    return base.launch(Path(__file__).with_name("evolve.cpp"), STARTS, PANEL, clocks, outputs)


if __name__ == "__main__":
    raise SystemExit(main())
