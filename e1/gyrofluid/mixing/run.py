"""No selection or feedback; two controls and two first-face interventions."""

from pathlib import Path

from gyrofluid.inner import run as base
from gyrofluid.projected import run as old
from gyrofluid.twist import run as twist

LIMIT, name, paths = base.LIMIT, base.name, base.paths
RADIAL, COLD, PROBES, STARTS = old.RADIAL, old.COLD, old.PROBES, old.STARTS
ARMS = tuple("NPXM")
PANEL = tuple((*j[:3], arm, j[-1]) for j in old.PANEL if j[3] == "N" for arm in ARMS)


def field(arm):
    if arm not in ARMS:
        raise ValueError("unapproved arm")
    return "N" if arm == "N" else "P"


def clocks(job, content):
    if job not in PANEL and job not in STARTS:
        raise ValueError("outside the mixing panel")
    return old.clocks(job[:3], content)


def measured(code, samples):
    return old.measured(code, samples) | {"mix.f64", "action.f64", "powers.f64"}


def layout(job):
    if job not in PANEL:
        raise ValueError("unapproved request")
    return measured if job[:3] == RADIAL else twist.outputs


def main():
    for key in PROBES:
        if paths(key)[2].read_bytes() != paths(COLD)[2].read_bytes():
            raise ValueError("unmatched probe clock")
    return base.launch(Path(__file__).with_name("evolve.cpp"), STARTS, PANEL, clocks, layout=layout)


if __name__ == "__main__":
    raise SystemExit(main())
