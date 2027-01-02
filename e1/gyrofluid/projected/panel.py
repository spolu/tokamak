"""Require the exact archived N controls and distinct input schedules."""

from pathlib import Path

from gyrofluid import inputs
from gyrofluid.inner import audit
from gyrofluid.projected import run
from gyrofluid.slope import panel as baseline
from gyrofluid.slope import reduce as slopes
from gyrofluid.slope import run as measured
from gyrofluid.spatial.score import require
from gyrofluid.twist import panel, reduce
from gyrofluid.twist import run as twist


def archive(root, prior, inner, buffer, node, flux, drift, slope, probes):
    inputs.guard(
        root, prior, inner, buffer, node, flux, drift, slope, probes, Path(__file__).parent
    )
    _, radial = baseline.archive(root, prior, inner, buffer, node, flux, drift)
    old, _, main = audit.checked(
        slope, slopes.REV, slopes.PIN, measured.PANEL, radial, members=measured.outputs
    )
    data = panel.prepare(root, prior, inner, buffer)
    previous, _, signed = audit.checked(
        probes, reduce.REV, reduce.PIN, twist.PANEL, data, members=twist.outputs
    )
    for req in run.PANEL:
        if req[3] == "N":
            records = main if req[:3] == run.RADIAL else signed
            require(records[req]["exit"] == 0, "missing original N")
    packet = radial.copy()
    for start in run.STARTS[1:]:
        for path in map(str, run.paths(start)):
            require(packet.setdefault(path, data[path]) == data[path], "different geometries")
    require(len(packet) == 13, "wrong input roster")
    for start in run.STARTS:
        run.clocks(start, packet[str(run.paths(start)[2])])
    return old, previous, packet
