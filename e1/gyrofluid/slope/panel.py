"""Authenticate the drift controls. Send the original three input files only."""

from pathlib import Path

from gyrofluid import inputs
from gyrofluid.drift import panel, reduce
from gyrofluid.drift import run as old
from gyrofluid.inner import audit
from gyrofluid.slope import run
from gyrofluid.spatial.score import require


def archive(root, prior, inner, buffer, node, flux, drift):
    inputs.guard(root, prior, inner, buffer, node, flux, drift, Path(__file__).parent)
    _, packet = panel.archive(root, prior, inner, buffer, node, flux)
    folder, files, receipts = audit.checked(
        drift, reduce.REV, reduce.PIN, old.PANEL, packet, members=old.outputs
    )
    for sub in (1000, 2000):
        req = (*run.STARTS[0], "N", sub)
        require(receipts[req]["exit"] == 0, "missing N comparison")
    run.clocks(run.STARTS[0], files[str(run.paths(run.STARTS[0])[2])])
    return folder, files
