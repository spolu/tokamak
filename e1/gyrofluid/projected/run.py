"""One CPU panel, separated measured and signed clocks, no feedback from references."""

from pathlib import Path

from gyrofluid.inner import run as base
from gyrofluid.slope import run as slope
from gyrofluid.twist import run as twist

LIMIT, name, paths = base.LIMIT, base.name, base.paths
RADIAL = slope.STARTS[0]
COLD = ("00194", "cold", 0)
PROBES = tuple(key for key, (k, _, _) in twist.PROBES.items() if key[0] == COLD[0] and k == 4)
STARTS = (RADIAL, COLD, *PROBES)
ARMS = ("N", "P")
PANEL = tuple(
    (*start, arm, sub)
    for sub in (2000, 1000)
    for start in STARTS
    if start not in PROBES or sub == 1000 or twist.PROBES[start][1] == 1
    for arm in ARMS
)


def clocks(job, content):
    if job not in PANEL and job not in STARTS:
        raise ValueError("outside the projected panel")
    return slope.clocks(RADIAL, content) if job[:3] == RADIAL else twist.clocks(job, content)


def measured(code, samples):
    return slope.outputs(code, samples) | {"polynomial.f64", "coupling.f64"}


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
